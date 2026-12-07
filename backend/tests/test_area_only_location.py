"""면적 전용 위성 위치(수위계만 있는 지점의 둘레 구간)와 장면 파이프라인 예측의 좌표 메타데이터.

* 면적 전용 위치: 수위는 내지 않고 탐지 마스크에서 고정 상자 안 수체 화소만 센다 — 관측 지점 표에 그 지점이 나오고
  날짜별 수체 면적이 붙는다(금강1교, 2026-12-07).
* 예측 좌표: 센서별 공통 격자의 범위를 예측 결과에 붙여 지도 화면이 예측 마스크를 얹을 수 있게 한다.

토이 장면(test_gauge._geotiff_bytes): 좌상 (330000, 3910000), 64×64 화소(3 m), 왼쪽 절반(x < 330096)이 수체.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.gauge.location_area import (
    AREA_ONLY_MIN_COVERAGE,
    area_only_locations,
    area_only_record,
    scene_area_records,
    tile_water_area,
)
from backend.app.gauge.regions import level_record_key
from backend.app.main import create_app
from backend.app.pipeline import install_pipeline
from backend.app.services.artifacts import write_map_preview
from backend.app.services.inputs import GeoReference
from backend.tests.test_gauge import _geotiff_bytes, write_region
from backend.tests.test_scene_pipeline import (
    REGION_ID,
    GeoFakeRunner,
    _post_planet_scene,
    _steps,
    _write_regions,
)
from backend.tests.test_wbms import make_wbms_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "scripts" / "add_area_only_location.py"

# 장면 안에 온전히 드는 120 m 구간: 40×40 화소 중 x < 330096 인 22열이 수체 → 22 × 40 × 9 m²
SPAN_BBOX = [330030.0, 3909850.0, 330150.0, 3909970.0]
SPAN_AREA_KM2 = 22 * 40 * 9 / 1e6
# 장면 오른쪽 밖으로 걸친 구간: 유효 화소 14/40 = 35%
EDGE_BBOX = [330150.0, 3909850.0, 330270.0, 3909970.0]
SPAN_LOCATION = {
    "name_ko": "B 지점 부근 120 m 구간(면적 전용)", "gauge_station": "B", "crs": "EPSG:32652",
    "bbox_epsg32652": SPAN_BBOX, "area_only": True,
}
EDGE_LOCATION = {"name_ko": "장면 가장자리", "gauge_station": "", "crs": "EPSG:32652", "bbox_epsg32652": EDGE_BBOX, "area_only": True}


def _mask_file(tmp_path: Path, name: str = "mask_src.tif") -> Path:
    _geotiff_bytes(tmp_path, name, mask=True)
    return tmp_path / name


def _patch_manifest(region_dir: Path, **changes) -> None:
    path = region_dir / "region.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(manifest.get(key), dict):
            manifest[key].update(value)
        else:
            manifest[key] = value
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _add_locations(region_dir: Path, **locations) -> None:
    path = region_dir / "region.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["satellite"]["locations"].update(locations)
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _pipeline_app(tmp_path: Path, *, locations: dict | None = None, liaison: dict | None = None):
    """test_scene_pipeline._app 과 같은 구성에 토이 지역 위치·연계 이름을 더한다."""

    builtin = tmp_path / "builtin"
    _write_regions(builtin)
    if locations:
        _add_locations(builtin / REGION_ID, **locations)
    if liaison:
        _patch_manifest(builtin / REGION_ID, liaison=liaison)
    wbms_settings = dataclasses.replace(make_wbms_settings(tmp_path), product_dir=tmp_path / "products")
    settings = Settings(result_dir=tmp_path / "results", regions_dir=builtin, regions_user_dir=tmp_path / "user")
    app = create_app(settings, wbms_settings)
    runner = GeoFakeRunner(tmp_path)
    app.state.wbms_segmentation.runner = runner
    app.state.wbms_fusion.runner = runner
    install_pipeline(app, poll_s=0.02)
    client = TestClient(app)
    client.wbms_settings = wbms_settings  # 시험이 ③ 용 DEM 을 심을 자리
    return client


# ── 구간 면적 세기 ────────────────────────────────────────────────────────────────────


def test_tile_area_counts_water_pixels_inside_the_box(tmp_path: Path) -> None:
    mask = _mask_file(tmp_path)
    measured = tile_water_area(mask, SPAN_BBOX)
    assert measured == {"water_area_km2": pytest.approx(SPAN_AREA_KM2), "aoi_coverage": 1.0, "pixel_m": 3.0}
    edge = tile_water_area(mask, EDGE_BBOX)
    assert edge["aoi_coverage"] == pytest.approx(0.35) and edge["water_area_km2"] == 0.0
    assert tile_water_area(tmp_path / "missing.tif", SPAN_BBOX) is None


def test_record_has_area_but_no_level_and_half_covered_boxes_are_refused(tmp_path: Path) -> None:
    mask = _mask_file(tmp_path)
    record, reason = area_only_record("span", SPAN_LOCATION, date="2020-03-01T00:00:00", satellite="PlanetScope", mask_path=mask, source="m.tif")
    assert reason is None
    assert record["date"] == "2020-03-01" and record["loc_id"] == "span" and record["satellite"] == "PlanetScope"
    assert record["water_level_m"] is None and record["corrected_water_level_m"] is None and record["area_only"] is True
    assert record["water_area_km2"] == pytest.approx(SPAN_AREA_KM2) and record["aoi_coverage"] == 1.0
    assert "quality" not in record  # 수위 품질 칸은 수위 기록의 것이다 — 면적 전용 기록에는 붙이지 않는다
    refused, why = area_only_record("edge", EDGE_LOCATION, date="2020-03-01", satellite="PlanetScope", mask_path=mask, source="m.tif")
    assert refused is None and "35%" in why and AREA_ONLY_MIN_COVERAGE > 0.35
    assert area_only_record("x", {"area_only": True}, date="2020-03-01", satellite="S", mask_path=mask, source="m")[1].startswith("위치에 상자")


def test_only_marked_locations_with_a_box_count_as_area_only(tmp_path: Path) -> None:
    locations = {"span": SPAN_LOCATION, "level": {"bbox_epsg32652": SPAN_BBOX}, "broken": {"area_only": True, "bbox_epsg32652": [1, 2, 3]}}
    assert list(area_only_locations(locations)) == ["span"]
    mask = _mask_file(tmp_path)
    scenes = [
        {"scene_id": "a", "date": "2020-03-01", "sensor": "PlanetScope", "source_mask": mask.name, "detection_available": True},
        {"scene_id": "b", "date": "2020-03-02", "sensor": "PlanetScope", "source_mask": "none.tif", "detection_available": True},
    ]
    records, skipped = scene_area_records({"span": SPAN_LOCATION, "edge": EDGE_LOCATION}, scenes, root=tmp_path)
    assert [(r["date"], r["loc_id"]) for r in records] == [("2020-03-01", "span")]
    assert {(s["scene_id"], s["loc_id"]) for s in skipped} == {("a", "edge"), ("b", "span"), ("b", "edge")}


def test_level_record_key_normalises_date_and_case() -> None:
    assert level_record_key({"date": "20200301", "loc_id": "Span", "satellite": "PlanetScope"}) == ("2020-03-01", "span", "planetscope")
    assert level_record_key({"date": "2020-03-01T09:00:00", "loc_id": "span", "satellite": "planetscope"}) == ("2020-03-01", "span", "planetscope")


# ── 사용자 사본이 먼저 생긴 설치: 내장본에 뒤늦게 더한 위치·기록이 읽힌다 ─────────────────────


def test_user_copy_made_before_the_location_existed_still_shows_it(tmp_path: Path) -> None:
    builtin = tmp_path / "builtin"
    region_dir = write_region(builtin)
    settings = Settings(result_dir=tmp_path / "results", regions_dir=builtin, regions_user_dir=tmp_path / "user")
    first = TestClient(create_app(settings))
    registry = first.app.state.regions
    registry.artifacts_write_dir("toy")
    user_sat = registry.satellite_write_dir("toy")
    assert (tmp_path / "user" / "toy" / "region.json").is_file() and (user_sat / "levels.json").is_file()
    # 사본에만 있는 기록(운영 중 올린 장면) 하나, 내장 기록을 고친 것 하나
    user_levels = json.loads((user_sat / "levels.json").read_text(encoding="utf-8"))
    user_levels["records"][0]["corrected_water_level_m"] = 2.55
    user_levels["records"].append({"date": "2026-01-05", "loc_id": "gupo", "satellite": "ICEYE", "water_level_m": 0.3})
    (user_sat / "levels.json").write_text(json.dumps(user_levels), encoding="utf-8")

    # 앱이 새 판으로 바뀌어 내장본에 위치와 그 기록이 늘었다
    _add_locations(region_dir, span=SPAN_LOCATION)
    _patch_manifest(region_dir, liaison={"site_ids": {"smss": "toysite"}})
    builtin_levels_path = region_dir / "satellite" / "levels.json"
    builtin_levels = json.loads(builtin_levels_path.read_text(encoding="utf-8"))
    builtin_levels["records"].append(
        {"date": "2023-06-01", "loc_id": "span", "satellite": "PlanetScope", "water_level_m": None, "water_area_km2": 0.0079, "area_only": True}
    )
    builtin_levels_path.write_text(json.dumps(builtin_levels), encoding="utf-8")

    client = TestClient(create_app(settings))
    region = client.app.state.regions.get("toy")
    assert "span" not in (region.manifest["satellite"]["locations"])  # 사본 선언에는 없다
    assert set(region.satellite_locations()) == {"gupo", "span"}
    assert region.site_aliases() == {"smss": "toysite"}
    detail = client.get("/api/v1/regions/toy").json()
    assert set(detail["satellite_locations"]) == {"gupo", "span"} and detail["satellite_locations"]["span"]["area_only"] is True

    records = client.get("/api/v1/regions/toy/satellite/levels").json()["records"]
    keys = [(r["date"], r["loc_id"], r["satellite"]) for r in records]
    assert len(keys) == len(set(keys)) == 4
    assert ("2023-06-01", "span", "PlanetScope") in keys and ("2026-01-05", "gupo", "ICEYE") in keys
    kept = next(r for r in records if (r["date"], r["loc_id"]) == ("2023-06-01", "gupo"))
    assert kept["corrected_water_level_m"] == 2.55  # 같은 기록은 사본 것이 이긴다


def test_levels_of_an_unlinked_station_come_through_its_area_only_location(tmp_path: Path) -> None:
    builtin = tmp_path / "builtin"
    region_dir = write_region(builtin)
    _add_locations(region_dir, span=SPAN_LOCATION)
    levels_path = region_dir / "satellite" / "levels.json"
    levels = json.loads(levels_path.read_text(encoding="utf-8"))
    levels["records"].append(
        {"date": "2019-06-01", "loc_id": "span", "satellite": "PlanetScope", "water_level_m": None, "water_area_km2": 0.0079,
         "corrected_water_level_m": None, "area_only": True}
    )
    levels_path.write_text(json.dumps(levels), encoding="utf-8")
    client = TestClient(create_app(Settings(result_dir=tmp_path / "results", regions_dir=builtin, regions_user_dir=tmp_path / "user")))
    series = client.app.state.regions.load_series("toy")
    gauge_b = {str(r["date"]): float(r["water_level_m"]) for r in series.raw_rows["B"]}
    assert "2019-06-01" in gauge_b

    by_station = client.get("/api/v1/regions/toy/satellite/levels", params={"station_id": "B"}).json()
    assert by_station["loc_id"] == "span" and by_station["location"]["area_only"] is True and by_station["n"] == 1
    row = by_station["records"][0]
    assert row["water_level_m"] is None and row["water_area_km2"] == 0.0079
    assert row["gauge_station"] == "B" and row["gauge_level_m"] == pytest.approx(gauge_b["2019-06-01"])
    assert row["corrected_minus_gauge_m"] is None and by_station["comparison"] is None

    # 지점을 고르지 않은 조회도 기록마다 그 위치의 수위계 값을 붙인다. 수위계와 이어지지 않은 위치(other)는 비운다
    everything = client.get("/api/v1/regions/toy/satellite/levels").json()
    assert everything["station_id"] is None and everything["comparison"] is None
    by_loc = {r["loc_id"]: r for r in everything["records"]}
    assert by_loc["span"]["gauge_station"] == "B" and by_loc["span"]["gauge_level_m"] == pytest.approx(gauge_b["2019-06-01"])
    assert by_loc["gupo"]["gauge_station"] == "A"
    assert by_loc["other"]["gauge_station"] is None and by_loc["other"]["gauge_level_m"] is None

    # 위치 id 로 지점 주소를 불러도 닿는다(연결 지점 gupo → A 와 같은 규칙)
    registry = client.app.state.regions
    assert registry.resolve_station_id("toy", "span") == "B" and registry.resolve_station_id("toy", "gupo") == "A"
    assert client.get("/api/v1/regions/toy/gauge/span/series").json()["station"]["id"] == "B"


# ── 파이프라인: 새 장면마다 면적 전용 기록이 남는다 ─────────────────────────────────────


def _seed_busan_optic_dem(client: TestClient) -> None:
    dem = client.wbms_settings.aux_dir / "DEM_busan_ngii3m" / "ngii_busan_32652_3m_topofilled.tif"
    dem.parent.mkdir(parents=True, exist_ok=True)
    dem.write_bytes(b"dem")


def _day_records(client: TestClient, day: str) -> list[dict]:
    return client.get(f"/api/v1/regions/{REGION_ID}/satellite/levels", params={"start": day, "end": day}).json()["records"]


def test_pipeline_leaves_an_area_record_next_to_the_level_records(tmp_path: Path) -> None:
    client = _pipeline_app(tmp_path, locations={"span": SPAN_LOCATION, "edge": EDGE_LOCATION})
    _seed_busan_optic_dem(client)
    payload = _post_planet_scene(client, tmp_path, "20200301")
    levels_step = _steps(payload)["levels"]
    assert levels_step["status"] == "done", levels_step
    assert "면적 전용 1지점" in levels_step["detail"] and "span" in levels_step["detail"] and "edge" in levels_step["detail"]
    records = _day_records(client, "2020-03-01")
    span = [r for r in records if r["loc_id"] == "span"]
    assert len(span) == 1 and not [r for r in records if r["loc_id"] == "edge"]
    assert span[0]["water_level_m"] is None and span[0]["area_only"] is True
    assert span[0]["water_area_km2"] == pytest.approx(SPAN_AREA_KM2) and span[0]["satellite"] == "PlanetScope"
    assert span[0]["gauge_station"] == "B" and span[0]["pipeline_id"]
    level_rows = [r for r in records if r["loc_id"] != "span"]
    assert level_rows and all(r["water_level_m"] is not None and not r.get("area_only") for r in level_rows)  # ③ 수위 기록은 그대로
    # 같은 날짜를 다시 넣어도 기록은 하나다
    _post_planet_scene(client, tmp_path, "20200301")
    assert len([r for r in _day_records(client, "2020-03-01") if r["loc_id"] == "span"]) == 1


def test_scene_folder_files_keep_level_records_apart_and_forecast_the_linked_station(tmp_path: Path) -> None:
    client = _pipeline_app(tmp_path, locations={"span": SPAN_LOCATION})
    _seed_busan_optic_dem(client)
    _post_planet_scene(client, tmp_path, "20200301")
    files = "/api/v1/scenes/20200301_PlanetScope/files"
    # levels.json: 받는 쪽이 water_level_m 을 숫자로 읽는 records 에는 수위 기록만, 면적만 센 기록은 따로
    levels = client.get(f"{files}/levels.json").json()
    assert levels["n"] == len(levels["records"]) >= 1
    assert all(r["water_level_m"] is not None and not r.get("area_only") for r in levels["records"])
    assert levels["n_area_only"] == 1 and [r["loc_id"] for r in levels["area_only_records"]] == ["span"]
    assert levels["area_only_records"][0]["water_level_m"] is None
    assert levels["area_only_records"][0]["water_area_km2"] == pytest.approx(SPAN_AREA_KM2)
    assert "area_only_records" in levels["note_ko"]
    # level_forecast.json: 면적 전용 위치에 이어진 지점(B)의 수위 전망도 같이 나간다
    forecast = client.get(f"{files}/level_forecast.json").json()
    assert {s["station_id"]: s["loc_id"] for s in forecast["stations"]} == {"A": "gupo", "B": "span"} and forecast["n"] == 2
    # 이미 써 둔 전망 파일을 다시 쓸지 볼 때도 같은 지점 목록을 쓴다(다르면 매번 '지점 구성 변경'으로 다시 쓴다)
    assert client.app.state.scene_pipeline._region_links(REGION_ID) == {"A": "gupo", "B": "span"}


def test_scene_levels_file_has_no_area_only_part_without_such_locations(tmp_path: Path) -> None:
    client = _pipeline_app(tmp_path)
    _seed_busan_optic_dem(client)
    _post_planet_scene(client, tmp_path, "20200301")
    levels = client.get("/api/v1/scenes/20200301_PlanetScope/files/levels.json").json()
    assert levels["n"] == len(levels["records"]) >= 1 and "area_only_records" not in levels and "n_area_only" not in levels
    forecast = client.get("/api/v1/scenes/20200301_PlanetScope/files/level_forecast.json").json()
    assert [s["station_id"] for s in forecast["stations"]] == ["A"]


def test_area_record_is_kept_even_when_the_level_step_cannot_run(tmp_path: Path) -> None:
    """③ 수위 산출이 건너뛰어져도(DEM 없음) 면적 전용 기록은 남고, 사유는 단계 설명에 적힌다."""

    client = _pipeline_app(tmp_path, locations={"span": SPAN_LOCATION})
    payload = _post_planet_scene(client, tmp_path, "20200301")
    levels_step = _steps(payload)["levels"]
    assert levels_step["status"] == "done" and "위성 수위 건너뜀" in levels_step["detail"] and "DEM" in levels_step["detail"]
    records = _day_records(client, "2020-03-01")
    assert [r["loc_id"] for r in records] == ["span"] and records[0]["water_area_km2"] == pytest.approx(SPAN_AREA_KM2)
    assert payload["outputs"]["levels_url"]

    # 면적 전용 위치가 없는 지역은 예전 그대로 건너뜀으로 남는다
    plain = _pipeline_app(tmp_path / "plain")
    untouched = _steps(_post_planet_scene(plain, tmp_path, "20200301"))["levels"]
    assert untouched["status"] == "skipped" and "DEM" in untouched["detail"] and "면적 전용" not in untouched["detail"]


def test_area_fill_backfills_scenes_that_came_before_the_location(tmp_path: Path) -> None:
    """위치가 생기기 전에 올린 장면 — 채우기 요청 한 번으로 기록이 생기고, 다시 부르면 그대로다."""

    client = _pipeline_app(tmp_path)
    _post_planet_scene(client, tmp_path, "20200301")
    _post_planet_scene(client, tmp_path, "20200302")
    empty = client.post(f"/api/v1/regions/{REGION_ID}/satellite/levels/area-fill").json()
    assert empty["locations"] == [] and empty["added"] == 0 and "없습니다" in empty["note_ko"]

    # 운영 중 판이 올라가 내장본에 위치가 생겼다 — 사용자 사본(장면을 올리며 생긴 것)의 선언에는 그 위치가 없다
    _add_locations(tmp_path / "builtin" / REGION_ID, span=SPAN_LOCATION, edge=EDGE_LOCATION)
    user_manifest = json.loads((tmp_path / "user" / REGION_ID / "region.json").read_text(encoding="utf-8"))
    assert "span" not in user_manifest["satellite"]["locations"]
    filled = client.post(f"/api/v1/regions/{REGION_ID}/satellite/levels/area-fill")
    assert filled.status_code == 200, filled.text
    body = filled.json()
    assert body["locations"] == ["edge", "span"] and body["scenes"] == 2 and body["added"] == 2 and body["already"] == 0
    assert {(s["scene_id"], s["loc_id"]) for s in body["skipped"]} == {("20200301_PlanetScope", "edge"), ("20200302_PlanetScope", "edge")}
    assert [(r["date"], r["loc_id"], r["scene_id"]) for r in body["records"]] == [
        ("2020-03-01", "span", "20200301_PlanetScope"), ("2020-03-02", "span", "20200302_PlanetScope"),
    ]
    assert all(r["water_area_km2"] == pytest.approx(SPAN_AREA_KM2) and not str(r["source"]).startswith("/") for r in body["records"])
    stored = client.get(f"/api/v1/regions/{REGION_ID}/satellite/levels", params={"station_id": "B"}).json()
    assert stored["n"] == 2 and [r["date"] for r in stored["records"]] == ["2020-03-01", "2020-03-02"]
    before = len(client.get(f"/api/v1/regions/{REGION_ID}/satellite/levels").json()["records"])

    second = client.post(f"/api/v1/regions/{REGION_ID}/satellite/levels/area-fill").json()
    assert second["added"] == 0 and second["already"] == 2
    forced = client.post(f"/api/v1/regions/{REGION_ID}/satellite/levels/area-fill", params={"force": "true"}).json()
    assert forced["added"] == 2 and forced["already"] == 0
    assert len(client.get(f"/api/v1/regions/{REGION_ID}/satellite/levels").json()["records"]) == before
    assert client.post("/api/v1/regions/nope/satellite/levels/area-fill").status_code == 404


# ── 내장 지역: 금강1교 ────────────────────────────────────────────────────────────────


def test_builtin_geumgang1gyo_is_an_area_only_location_with_scene_areas(tmp_path: Path) -> None:
    settings = Settings(result_dir=tmp_path / "results", regions_user_dir=tmp_path / "user")
    client = TestClient(create_app(settings))
    detail = client.get("/api/v1/regions/geum_daecheong").json()
    location = detail["satellite_locations"]["geumgang1gyo"]
    assert location["gauge_station"] == "금강1교" and location["area_only"] is True and location["obscd"] == "3008695"
    minx, miny, maxx, maxy = location["bbox_epsg32652"]
    assert (maxx - minx, maxy - miny) == (600, 600)
    assert "금강1교" not in json.loads((REPO_ROOT / "regions/geum_daecheong/region.json").read_text(encoding="utf-8"))["gauge"]["satellite_location_links"]

    levels = client.get("/api/v1/regions/geum_daecheong/satellite/levels", params={"station_id": "금강1교"}).json()
    assert levels["loc_id"] == "geumgang1gyo" and levels["n"] == 9
    assert all(r["water_level_m"] is None and r["area_only"] is True and r["aoi_coverage"] >= AREA_ONLY_MIN_COVERAGE for r in levels["records"])
    assert all(0.0 < r["water_area_km2"] < 0.36 for r in levels["records"])  # 구간 넓이 0.36 km² 안
    assert all(r["gauge_station"] == "금강1교" and r["gauge_level_m"] is not None for r in levels["records"])
    # 수위 산출 지점 세 곳의 기록 수는 그대로다
    everything = client.get("/api/v1/regions/geum_daecheong/satellite/levels").json()["records"]
    assert len(everything) - 9 == len([r for r in everything if not r.get("area_only")])
    assert client.get("/api/v1/regions/geum_daecheong/gauge/geumgang1gyo/series").json()["station"]["id"] == "금강1교"
    registry = client.app.state.regions
    assert registry.get("geum_daecheong").site_aliases() == {"smss": "daecheong"}
    assert registry.get("nakdong_busan").site_aliases() == {"smss": "busan"}


# ── 예측 결과의 좌표 메타데이터와 지도용 미리보기 ───────────────────────────────────────


def test_map_preview_needs_a_reference_and_bounds(tmp_path: Path) -> None:
    mask = np.zeros((8, 8), np.uint8)
    reference = GeoReference(crs="EPSG:32652", transform=(3.0, 0.0, 330000.0, 0.0, -3.0, 3910000.0), width=8, height=8)
    assert write_map_preview(tmp_path, mask, 1, None, (127.0, 36.0, 127.1, 36.1)) is None
    assert write_map_preview(tmp_path, mask, 1, reference, None) is None
    assert write_map_preview(tmp_path, mask, 1, reference, (127.1, 36.0, 127.0, 36.1)) is None
    assert not list(tmp_path.glob("*_map.png"))


def test_pipeline_prediction_carries_coordinates_and_a_map_preview(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.warp import transform as warp_transform

    client = _pipeline_app(tmp_path, liaison={"site_ids": {"smss": "toysite"}})
    for day in ("20200301", "20200302"):
        _post_planet_scene(client, tmp_path, day)
    last = _post_planet_scene(client, tmp_path, "20200303")
    assert _steps(last)["predict"]["status"] == "done"
    prediction = client.get(last["outputs"]["prediction_url"]).json()
    assert prediction["input"]["georeferenced"] is True
    meta = prediction["input"]["source_metadata"]
    assert meta["region_id"] == REGION_ID and meta["site_id"] == "toysite" and meta["crs"] == "EPSG:32652"
    scenes = client.get(f"/api/v1/regions/{REGION_ID}/satellite/scenes").json()["scenes"]
    frame = next(s for s in scenes if s["scene_id"] == "20200303_PlanetScope")["frame"]
    assert meta["bounds_epsg32652"] == [float(v) for v in frame["bounds_epsg32652"]]
    minx, miny, maxx, maxy = meta["bounds_epsg32652"]
    lons, lats = warp_transform("EPSG:32652", "EPSG:4326", [minx, maxx, maxx, minx], [maxy, maxy, miny, miny])
    west, south, east, north = meta["bounds_wgs84"]
    assert (west, south, east, north) == pytest.approx((min(lons), min(lats), max(lons), max(lats)), abs=1e-6)
    assert len(meta["footprint_lonlat"]) == 4 and meta["footprint_lonlat"][0] == pytest.approx([lons[0], lats[0]], abs=1e-6)

    step = prediction["steps"][0]
    assert step["preview_png_url"].endswith("/files/mask_001_map.png") and step["mask_tif_url"].endswith("/files/mask_001.tif")
    names = {a["url"].rsplit("/", 1)[-1]: a["kind"] for a in prediction["artifacts"]}
    assert names["mask_001_map.png"] == "preview" and names["mask_001.png"] == "preview" and names["mask_001.tif"] == "raster"
    # 지도용 그림: 네 변이 bounds_wgs84 인 북향 격자. 장면 왼쪽 절반이 수체이므로 서쪽 절반이 물이다
    shot = np.asarray(Image.open(io.BytesIO(client.get(step["preview_png_url"]).content)))
    assert shot.ndim == 2 and set(np.unique(shot)) <= {0, 255}
    def at(x: float, y: float) -> int:  # 투영좌표 한 점이 지도용 그림에서 갖는 값
        lon, lat = (v[0] for v in warp_transform("EPSG:32652", "EPSG:4326", [x], [y]))
        col = int((lon - west) / (east - west) * shot.shape[1])
        row = int((north - lat) / (north - south) * shot.shape[0])
        return int(shot[row, col])

    mid_y = (miny + maxy) / 2
    assert at(minx + 6.0, maxy - 6.0) == 255 and at(minx + 6.0, miny + 6.0) == 255  # 서쪽 두 모서리 안쪽은 물
    assert at(maxx - 6.0, maxy - 6.0) == 0 and at(maxx - 6.0, miny + 6.0) == 0      # 동쪽 두 모서리 안쪽은 물이 아님
    assert at(minx + 90.0, mid_y) == 255 and at(minx + 102.0, mid_y) == 0           # 경계(x = 330096) 양쪽 6 m
    assert 0.45 < (shot == 255).mean() < 0.5  # 프레임 절반이 물, 기울어진 만큼 네 귀퉁이가 빈다
    # 프레임 격자 GeoTIFF 는 좌표를 가진다
    tif_path = tmp_path / "pred.tif"
    tif_path.write_bytes(client.get(step["mask_tif_url"]).content)
    with rasterio.open(tif_path) as ds:
        assert ds.crs.to_epsg() == 32652
        assert (ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top) == pytest.approx((minx, miny, maxx, maxy), abs=1e-3)

    # 목록을 지역·사이트로 거른다
    listing = client.get("/api/v1/predictions").json()
    assert listing["total"] >= 1
    assert client.get("/api/v1/predictions", params={"region_id": REGION_ID}).json()["total"] == listing["total"]
    assert client.get("/api/v1/predictions", params={"site_id": "toysite"}).json()["items"][0]["id"] == prediction["id"]
    assert client.get("/api/v1/predictions", params={"site_id": "elsewhere"}).json() == {"items": [], "total": 0}
    assert client.get("/api/v1/predictions", params={"region_id": "nope"}).json()["total"] == 0


def test_uploaded_sequences_keep_the_frame_grid_preview(tmp_path: Path) -> None:
    """직접 올린 마스크 시퀀스(좌표 없는 PNG)는 예전 그대로 — 지도용 사본도 좌표 메타도 없다."""

    client = TestClient(create_app(Settings(result_dir=tmp_path / "results", regions_user_dir=tmp_path / "user")))
    files = []
    for index in range(3):
        frame = np.zeros((16, 16), np.uint8)
        frame[:, : 6 + index] = 255
        buffer = io.BytesIO()
        Image.fromarray(frame, mode="L").save(buffer, format="PNG")
        files.append(("files", (f"m{index}.png", buffer.getvalue(), "image/png")))
    response = client.post("/api/v1/predictions", data={"model_id": "persistence", "horizon_steps": "1"}, files=files)
    assert response.status_code in (200, 201), response.text
    body = response.json()
    assert body["input"]["georeferenced"] is False and "bounds_wgs84" not in (body["input"]["source_metadata"] or {})
    assert body["steps"][0]["preview_png_url"].endswith("/files/mask_001.png")
    assert not [a for a in body["artifacts"] if a["url"].endswith("_map.png")]
    assert client.get("/api/v1/predictions", params={"region_id": REGION_ID}).json()["total"] == 0


# ── 내장 지역에 면적 전용 위치를 더하는 도구 ────────────────────────────────────────────


@pytest.fixture()
def tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    spec = importlib.util.spec_from_file_location("watercast_add_area_only_location_tool", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "repo"
    region_dir = write_region(root / "regions")
    mask = root / "data" / "mask.tif"
    mask.parent.mkdir(parents=True)
    mask.write_bytes(_geotiff_bytes(tmp_path, "tool_mask.tif", mask=True))
    (region_dir / "satellite" / "scenes.json").write_text(json.dumps({"scenes": [
        {"scene_id": "20200301_PlanetScope", "date": "2020-03-01", "sensor": "PlanetScope", "source_mask": "data/mask.tif", "detection_available": True},
        {"scene_id": "20200302_PlanetScope", "date": "2020-03-02", "sensor": "PlanetScope", "source_mask": "data/none.tif", "detection_available": True},
    ]}), encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "REGIONS_DIR", root / "regions")
    return module, region_dir


def _run_tool(module, monkeypatch: pytest.MonkeyPatch, *extra: str) -> int:
    from rasterio.warp import transform as warp_transform

    lons, lats = warp_transform("EPSG:32652", "EPSG:4326", [330090.0], [3909910.0])
    argv = ["add_area_only_location.py", "--region", "toy", "--loc-id", "span", "--station", "B",
            "--lon", f"{lons[0]:.7f}", "--lat", f"{lats[0]:.7f}", "--size-m", "120", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return module.main()


def test_tool_adds_the_location_and_its_scene_areas_once(tool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    pytest.importorskip("rasterio")
    module, region_dir = tool
    manifest_before = (region_dir / "region.json").read_text(encoding="utf-8")
    assert _run_tool(module, monkeypatch, "--dry-run") == 0
    assert "dry-run" in capsys.readouterr().out and (region_dir / "region.json").read_text(encoding="utf-8") == manifest_before

    assert _run_tool(module, monkeypatch) == 0
    out = capsys.readouterr().out
    assert "[완료] 기록 1건, 건너뜀 1건" in out
    manifest = json.loads((region_dir / "region.json").read_text(encoding="utf-8"))
    location = manifest["satellite"]["locations"]["span"]
    assert location["area_only"] is True and location["gauge_station"] == "B"
    assert location["bbox_epsg32652"] == [330030, 3909849, 330150, 3909969]  # 좌표를 3 m 배수에 맞춘 120 m 상자
    assert manifest["gauge"]["satellite_location_links"] == {"A": "gupo"}  # 수위 연결은 건드리지 않는다
    levels = json.loads((region_dir / "satellite" / "levels.json").read_text(encoding="utf-8"))
    span = [r for r in levels["records"] if r["loc_id"] == "span"]
    assert len(span) == 1 and span[0]["water_area_km2"] == pytest.approx(SPAN_AREA_KM2) and span[0]["water_level_m"] is None
    assert len(levels["records"]) == 3 and "area_only" in levels["note_ko"]

    assert _run_tool(module, monkeypatch) == 0  # 다시 돌려도 늘지 않는다
    again = json.loads((region_dir / "satellite" / "levels.json").read_text(encoding="utf-8"))
    assert again == levels


def test_tool_refuses_unknown_stations_and_level_locations(tool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    module, region_dir = tool
    before = (region_dir / "region.json").read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--region", "toy", "--loc-id", "span", "--station", "없는지점", "--lon", "127.0", "--lat", "36.0"])
    assert module.main() == 2 and "없습니다" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["x", "--region", "toy", "--loc-id", "gupo", "--station", "A", "--lon", "127.0", "--lat", "36.0"])
    assert module.main() == 2 and "수위 산출 위치" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["x", "--region", "nope", "--loc-id", "span", "--station", "A", "--lon", "127.0", "--lat", "36.0"])
    assert module.main() == 2
    assert (region_dir / "region.json").read_text(encoding="utf-8") == before
