"""수위표 기준면(영점표고) 변경 보정 — 발표값을 모델이 학습한 기준으로 되돌리는 규칙과 지역 레지스트리 연결."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.gauge.datum import (
    correct_daily_rows,
    correct_hourly_rows,
    daily_fraction,
    find_station_datum,
    level_reference,
    load_datum,
    parse_datum_document,
    parse_effective,
    suspect_steps,
)
from backend.app.gauge.regions import RegionRegistry
from backend.app.main import create_app

from .test_gauge import PLUGIN_SPECS

REAL_REGIONS_DIR = Path(__file__).resolve().parents[2] / "regions"
needs_busan = pytest.mark.skipif(not (REAL_REGIONS_DIR / "nakdong_busan" / "gauge" / "datum.json").is_file(), reason="저장소 내장 지역이 없다")

OFFSET = 10.41
GUPO = {
    "schema": "watercast.gauge.datum/1",
    "stations": {
        "구포대교": {
            "source_code": "2022680",
            "reference": {"kind": "staff_gauge", "zero_elevation_el_m": -1.569, "zero_elevation_current_el_m": -11.979},
            "shifts": [{"effective_from": "2026-01-01T00:00", "offset_m": OFFSET, "basis_ko": "wl_obsinfo gdt"}],
        },
        "대청댐": {"source_code": "3008690", "reference": {"kind": "elevation"}, "shifts": []},
    },
}


def _station(name: str = "구포대교"):
    return parse_datum_document(GUPO)[name]


def _published(first: dt.date, last: dt.date, *, level: float = 2.35, change: dt.date = dt.date(2026, 1, 1)) -> list[dict]:
    """WAMIS 가 내보내는 모양 — 변경일부터 새 기준, 그 전날은 24개 시각 중 하나만 새 기준."""

    rows = []
    day = first
    while day <= last:
        value = level + 0.01 * ((day.toordinal() % 5) - 2)
        if day >= change:
            value += OFFSET
        elif day == change - dt.timedelta(days=1):
            value += OFFSET / 24
        rows.append({"date": day.isoformat(), "water_level_m": round(value, 4)})
        day += dt.timedelta(days=1)
    return rows


# --- 날짜별 보정 비율 -------------------------------------------------------------------


def test_daily_fraction_counts_hours_at_or_after_the_change() -> None:
    midnight = dt.datetime(2026, 1, 1, 0, 0)
    assert daily_fraction(midnight, dt.date(2025, 12, 30)) == 0.0
    assert daily_fraction(midnight, dt.date(2025, 12, 31)) == pytest.approx(1 / 24)  # 그날의 마지막 시각(다음날 00시) 하나만 새 기준
    assert daily_fraction(midnight, dt.date(2026, 1, 1)) == 1.0
    one_am = dt.datetime(2026, 1, 1, 1, 0)  # 금강교: 01시부터 새 기준 → 전날 일 평균에는 섞이지 않는다
    assert daily_fraction(one_am, dt.date(2025, 12, 31)) == 0.0
    assert daily_fraction(one_am, dt.date(2026, 1, 1)) == 1.0
    assert daily_fraction(dt.datetime(2025, 12, 31, 12, 30), dt.date(2025, 12, 31)) == pytest.approx(0.5)  # 정시가 아니면 다음 정시부터


def test_parse_effective_accepts_iso_and_wamis_stamps() -> None:
    assert parse_effective("2026-01-01") == dt.datetime(2026, 1, 1)
    assert parse_effective("2026-01-01T01:00") == dt.datetime(2026, 1, 1, 1)
    assert parse_effective("20260101") == dt.datetime(2026, 1, 1)
    assert parse_effective("2025123124") == dt.datetime(2026, 1, 1, 0)  # WAMIS 의 24시 = 다음날 0시
    assert parse_effective("2026010101") == dt.datetime(2026, 1, 1, 1)


def test_datum_document_skips_broken_items_and_finds_by_source_code() -> None:
    table = parse_datum_document({
        "stations": {
            "A": {"source_code": "1111111", "shifts": [
                {"effective_from": "2026-01-01", "offset_m": 1.5},
                {"effective_from": "엉터리", "offset_m": 1.0},
                {"effective_from": "2027-01-01", "offset_m": "x"},
                {"effective_from": "2027-01-01", "offset_m": 0},
            ]},
            "B": "아님",
        }
    })
    assert set(table) == {"A"} and len(table["A"].shifts) == 1
    assert find_station_datum(table, "A").station_id == "A"
    assert find_station_datum(table, "다른 이름", "1111111").station_id == "A"  # 새 지역이 같은 관측소를 다른 이름으로 쓸 때
    assert find_station_datum(table, "다른 이름", "9999999") is None
    assert parse_datum_document([]) == {} and parse_datum_document({"stations": []}) == {}


# --- 일 자료 보정 ----------------------------------------------------------------------


def test_daily_correction_restores_model_reference_including_the_mixed_day() -> None:
    rows = _published(dt.date(2025, 12, 1), dt.date(2026, 1, 31))
    fixed, info = correct_daily_rows(rows, _station())
    assert max(r["water_level_m"] for r in fixed) < 2.4 and min(r["water_level_m"] for r in fixed) > 2.3
    by_date = {r["date"]: r["water_level_m"] for r in fixed}
    raw = {r["date"]: r["water_level_m"] for r in rows}
    assert by_date["2025-12-30"] == raw["2025-12-30"]
    assert by_date["2025-12-31"] == pytest.approx(raw["2025-12-31"] - OFFSET / 24, abs=1e-4)
    assert by_date["2026-01-01"] == pytest.approx(raw["2026-01-01"] - OFFSET, abs=1e-4)
    shift = info["shifts"][0]
    assert shift["check"] == "confirmed" and shift["applied"] is True and shift["observed_step_m"] == pytest.approx(OFFSET, abs=0.05)
    assert info["n_corrected"] == 32 and info["first_corrected"] == "2025-12-31" and info["applied_offset_latest_m"] == OFFSET
    assert rows[40]["water_level_m"] > 12  # 받은 행은 건드리지 않는다


def test_daily_correction_is_not_applied_twice_to_already_corrected_rows() -> None:
    rows = [{"date": r["date"], "water_level_m": 2.35} for r in _published(dt.date(2025, 12, 1), dt.date(2026, 1, 31))]
    fixed, info = correct_daily_rows(rows, _station())
    assert fixed == rows
    assert info["shifts"][0]["check"] == "absent" and info["shifts"][0]["applied"] is False and info["n_corrected"] == 0
    assert "보정하지 않았습니다" in info["note_ko"]


def test_daily_correction_waits_until_data_reaches_the_change() -> None:
    rows = _published(dt.date(2025, 11, 1), dt.date(2025, 12, 30))
    fixed, info = correct_daily_rows(rows, _station())
    assert fixed == rows and info["shifts"][0]["check"] == "not_reached" and info["applied_offset_latest_m"] == 0.0


def test_daily_correction_applies_when_the_step_cannot_be_checked() -> None:
    """변경 앞쪽 자료가 없으면 확인할 수 없다 — 원천이 새 기준으로만 내보내므로 설정대로 보정하고 그 사실을 남긴다."""

    rows = _published(dt.date(2026, 3, 1), dt.date(2026, 3, 20))
    fixed, info = correct_daily_rows(rows, _station())
    assert info["shifts"][0]["check"] == "unverified" and info["shifts"][0]["applied"] is True
    assert all(2.3 < r["water_level_m"] < 2.4 for r in fixed) and info["n_corrected"] == 20


def test_daily_correction_without_config_or_shifts_leaves_rows() -> None:
    rows = _published(dt.date(2025, 12, 20), dt.date(2026, 1, 10))
    assert correct_daily_rows(rows, None) == (rows, None)
    fixed, info = correct_daily_rows(rows, _station("대청댐"))
    assert fixed == rows and info["shifts"] == [] and info["n_corrected"] == 0 and info["note_ko"] == "기준면 변경 이력이 없습니다."


def test_daily_correction_ignores_blank_and_bad_rows() -> None:
    rows = _published(dt.date(2025, 12, 1), dt.date(2026, 1, 31))
    rows[5] = {"date": rows[5]["date"], "water_level_m": None}
    rows.append({"date": "날짜아님", "water_level_m": 3.0})
    fixed, info = correct_daily_rows(rows, _station())
    assert fixed[5]["water_level_m"] is None and fixed[-1]["water_level_m"] == 3.0
    assert info["shifts"][0]["check"] == "confirmed"


# --- 시 자료 보정 ----------------------------------------------------------------------


def _hourly(first: dt.datetime, hours: int, *, change: dt.datetime = dt.datetime(2026, 1, 1)) -> list[list]:
    rows = []
    for i in range(hours):
        stamp = first + dt.timedelta(hours=i)
        label = stamp - dt.timedelta(hours=1)  # WAMIS 표기: HH 1..24, 24 는 다음날 0시
        key = f"{label:%Y%m%d}{label.hour + 1:02d}"
        rows.append([key, round(2.35 + 0.01 * (i % 3) + (OFFSET if stamp >= change else 0.0), 3)])
    return rows


def test_hourly_correction_switches_exactly_at_the_change_hour() -> None:
    rows = _hourly(dt.datetime(2025, 12, 25, 1), 24 * 14)
    fixed, info = correct_hourly_rows(rows, _station())
    by_key = {k: v for k, v in fixed}
    raw = {k: v for k, v in rows}
    assert by_key["2025123123"] == raw["2025123123"]                      # 12-31 23시: 옛 기준 그대로
    assert by_key["2025123124"] == pytest.approx(raw["2025123124"] - OFFSET, abs=1e-3)  # 12-31 24시 = 1-1 0시: 새 기준
    assert all(2.3 < v < 2.4 for v in by_key.values())
    assert info["shifts"][0]["check"] == "confirmed" and info["applied_offset_latest_m"] == OFFSET
    assert info["n_corrected"] == sum(1 for _, v in rows if v > 12)


def test_hourly_correction_guards_like_daily() -> None:
    flat = [[k, 2.35] for k, _ in _hourly(dt.datetime(2025, 12, 25, 1), 24 * 14)]
    fixed, info = correct_hourly_rows(flat, _station())
    assert fixed == flat and info["shifts"][0]["check"] == "absent"
    early = _hourly(dt.datetime(2025, 12, 1, 1), 24 * 5)
    assert correct_hourly_rows(early, _station())[1]["shifts"][0]["check"] == "not_reached"
    late = _hourly(dt.datetime(2026, 6, 1, 1), 24 * 5)  # 시 자료를 변경 뒤부터 받기 시작한 지점
    fixed, info = correct_hourly_rows(late, _station())
    assert info["shifts"][0]["check"] == "unverified" and all(2.3 < v < 2.4 for _, v in fixed)


# --- 응답에 싣는 기준 -------------------------------------------------------------------


def test_level_reference_tells_el_conversion_and_published_difference() -> None:
    _rows, info = correct_daily_rows(_published(dt.date(2025, 12, 1), dt.date(2026, 1, 31)), _station())
    ref = level_reference(info)
    assert ref["kind"] == "staff_gauge" and ref["to_el_offset_m"] == -1.569 and ref["zero_elevation_el_m"] == -1.569
    assert ref["published_offset_m"] == OFFSET and ref["applied_offset_latest_m"] == OFFSET
    assert "EL.m" in ref["note_ko"] and "+10.41" in ref["note_ko"]
    # 자료가 아직 변경일에 못 미쳐도 '지금 발표값과의 차'는 같다(연계 화면이 원천 값과 견줄 때 쓴다)
    _rows, early = correct_daily_rows(_published(dt.date(2025, 11, 1), dt.date(2025, 12, 30)), _station())
    assert level_reference(early)["published_offset_m"] == OFFSET and level_reference(early)["applied_offset_latest_m"] == 0.0
    elevation = level_reference(correct_daily_rows([], _station("대청댐"))[1])
    assert elevation["kind"] == "elevation" and elevation["to_el_offset_m"] == 0.0 and elevation["published_offset_m"] == 0.0
    unknown = level_reference(None)
    assert unknown["kind"] == "unknown" and unknown["to_el_offset_m"] is None and unknown["shifts"] == []


def test_level_reference_ignores_a_change_scheduled_in_the_future() -> None:
    future = parse_datum_document({"stations": {"A": {"reference": {"kind": "staff_gauge", "zero_elevation_el_m": 1.0},
                                                      "shifts": [{"effective_from": "2099-01-01", "offset_m": 2.0}]}}})["A"]
    _rows, info = correct_daily_rows(_published(dt.date(2025, 12, 1), dt.date(2025, 12, 20)), future)
    assert level_reference(info)["published_offset_m"] == 0.0


# --- 설정에 없는 수준 이동 찾기 ----------------------------------------------------------


def test_suspect_steps_finds_persistent_one_day_shift_but_not_a_flood() -> None:
    rows = _published(dt.date(2025, 9, 1), dt.date(2026, 4, 30))
    found = suspect_steps(rows)
    assert len(found) == 1
    assert found[0]["date"] == "2026-01-01" and found[0]["at_year_boundary"] is True and found[0]["step_m"] == pytest.approx(OFFSET, abs=0.05)
    assert suspect_steps(rows, since="2026-02-01") == []
    flood = [{"date": r["date"], "water_level_m": 2.35} for r in rows]
    for i, bump in enumerate((1.8, 2.6, 2.2, 1.4, 0.8, 0.3)):  # 며칠 뒤 되돌아오는 홍수는 기준면 변경이 아니다
        flood[150 + i]["water_level_m"] = 2.35 + bump
    assert suspect_steps(flood) == []
    assert suspect_steps(rows[:40]) == []  # 자료가 짧으면 판단하지 않는다


# --- 지역 레지스트리 ---------------------------------------------------------------------


def test_registry_corrects_on_read_and_keeps_the_stored_file_as_published(tmp_path: Path) -> None:
    builtin = tmp_path / "builtin"
    region = builtin / "toy"
    (region / "gauge").mkdir(parents=True)
    (region / "region.json").write_text(json.dumps({
        "schema": "watercast.region/1", "id": "toy", "name": "장난감",
        "gauge": {"available": True, "series_file": "gauge/series.json"},
    }, ensure_ascii=False), encoding="utf-8")
    (region / "gauge" / "series.json").write_text(json.dumps({
        "schema": "watercast.gauge.series/1", "unit": "m",
        "stations": [{"id": "구포대교", "name": "구포대교", "source": "WAMIS", "source_code": "2022680"}, {"id": "옆지점", "name": "옆지점"}],
        "series": {"구포대교": _published(dt.date(2025, 10, 1), dt.date(2025, 12, 20)), "옆지점": _published(dt.date(2025, 10, 1), dt.date(2025, 12, 20))},
    }, ensure_ascii=False), encoding="utf-8")
    (region / "gauge" / "datum.json").write_text(json.dumps(GUPO, ensure_ascii=False), encoding="utf-8")
    registry = RegionRegistry(builtin, tmp_path / "user")

    before = registry.load_series("toy").station("구포대교")
    assert before.datum["shifts"][0]["check"] == "not_reached" and before.datum["n_corrected"] == 0
    assert registry.load_series("toy").station("옆지점").datum is None and "datum" not in registry.load_series("toy").station("옆지점").to_dict()

    station = registry.upsert_station_series("toy", "구포대교", _published(dt.date(2025, 12, 21), dt.date(2026, 2, 10)))
    assert list(station.period) == ["2025-10-01", "2026-02-10"]
    assert station.datum["shifts"][0]["check"] == "confirmed" and station.datum["first_corrected"] == "2025-12-31"
    series_set = registry.load_series("toy")
    values = series_set.series["구포대교"].y
    assert float(values.max()) < 2.4 and float(values.min()) > 2.3          # 예측기가 읽는 값: 모델 기준 한 줄
    assert max(r["water_level_m"] for r in series_set.raw_rows["구포대교"]) < 2.4  # 이력 응답도 같은 기준
    stored = json.loads((tmp_path / "user" / "toy" / "gauge" / "series.json").read_text(encoding="utf-8"))
    assert max(r["water_level_m"] for r in stored["series"]["구포대교"]) > 12.7  # 저장 파일은 발표값 그대로
    # 사용자 사본에는 datum.json 이 없다 — 내장 파일이 그대로 읽힌다(앱 묶음 교체로 설정이 닿는 경로)
    assert not (tmp_path / "user" / "toy" / "gauge" / "datum.json").exists()
    assert set(registry.load_datum("toy")) == {"구포대교", "대청댐"}
    # 사용자 사본에 파일을 두면 그것이 우선
    (tmp_path / "user" / "toy" / "gauge" / "datum.json").write_text(json.dumps({"stations": {}}), encoding="utf-8")
    assert registry.load_datum("toy") == {}
    assert registry.load_series("toy").station("구포대교").datum is not None  # 지역 파일에 없어도 내장 지역 전체에서 관측소 코드로 찾는다


@needs_busan
def test_builtin_datum_files_parse_and_leave_training_period_untouched(tmp_path: Path) -> None:
    for region_id, station_id, code, offset in (
        ("nakdong_busan", "구포대교", "2022680", 10.41),
        ("nakdong_busan", "삼랑진교", "2022610", 13.80),
        ("geum_mainstem", "금강교", "3012620", 2.02),
        ("seomjin_river", "읍내리", "4009665", 0.98),
    ):
        table = load_datum(REAL_REGIONS_DIR / region_id / "gauge" / "datum.json")
        item = table[station_id]
        assert item.source_code == code and len(item.shifts) == 1 and item.shifts[0].offset_m == pytest.approx(offset)
        assert item.shifts[0].effective_from.date() == dt.date(2026, 1, 1)
    assert load_datum(REAL_REGIONS_DIR / "seomjin_river" / "gauge" / "datum.json")["읍내리"].shifts[0].estimated is True
    daecheong = load_datum(REAL_REGIONS_DIR / "geum_daecheong" / "gauge" / "datum.json")
    # 댐 세 지점은 해발(EL.m), 금강1교는 수위표 읽음값(영점표고 EL.22.26 m). 단차는 없다
    assert {k: v.reference.get("kind") for k, v in daecheong.items()} == {
        "대청댐": "elevation", "대청조정지댐": "elevation", "대청댐방수로": "elevation", "금강1교": "staff_gauge",
    } and all(not v.shifts for v in daecheong.values())
    assert daecheong["금강1교"].source_code == "3008695" and daecheong["금강1교"].reference["zero_elevation_el_m"] == pytest.approx(22.26)

    registry = RegionRegistry(REAL_REGIONS_DIR, tmp_path / "user")
    series_set = registry.load_series("nakdong_busan")
    stored = json.loads((REAL_REGIONS_DIR / "nakdong_busan" / "gauge" / "series.json").read_text(encoding="utf-8"))
    gupo = series_set.station("구포대교")
    # 내장 자료(2015~2024)는 변경 전 구간이라 한 값도 바뀌지 않는다 — 학습·평가·TTA 수치가 그대로다
    assert gupo.datum["n_corrected"] == 0 and gupo.datum["shifts"][0]["check"] == "not_reached"
    assert series_set.raw_rows["구포대교"] == [dict(r) for r in stored["series"]["구포대교"]]
    assert gupo.period[1] == "2024-12-31"


@needs_busan
def test_builtin_busan_forecast_stays_in_model_reference_after_2026_upload(tmp_path: Path) -> None:
    """구포대교에 2026년 발표값(+10.41 m)을 그대로 올려도 이력·전망이 2 m 대에 머문다(문제 3 의 재현과 해소)."""

    settings = Settings(result_dir=tmp_path / "results", regions_dir=REAL_REGIONS_DIR, regions_user_dir=tmp_path / "user",
                        gauge_forecaster_plugins=PLUGIN_SPECS)
    client = TestClient(create_app(settings))
    rows = _published(dt.date(2025, 1, 1), dt.date(2026, 3, 31), level=2.36)
    uploaded = client.post("/api/v1/regions/nakdong_busan/gauge/gupo/series", json={"rows": rows, "replace": False, "station": {}})
    assert uploaded.status_code == 200, uploaded.text
    series = client.get("/api/v1/regions/nakdong_busan/gauge/gupo/series", params={"start": "2025-12-25", "end": "2026-01-05"}).json()
    assert [r["date"] for r in series["rows"]][0] == "2025-12-25" and all(2.3 < r["water_level_m"] < 2.45 for r in series["rows"])
    assert series["level_reference"]["kind"] == "staff_gauge" and series["level_reference"]["published_offset_m"] == 10.41
    assert series["level_reference"]["to_el_offset_m"] == pytest.approx(-1.569)
    assert series["station_alias"] == {"requested": "gupo", "resolved": "구포대교"}
    forecast = client.get("/api/v1/regions/nakdong_busan/gauge/2022680/forecast", params={"as_of": "2026-03-31", "horizon": 30}).json()
    assert forecast["as_of"] == "2026-03-31" and forecast["as_of_clamped"] is False
    values = [s["forecast_m"] for s in forecast["steps"]]
    assert len(values) == 30 and all(v is not None and 1.5 < v < 3.5 for v in values)  # 보정이 없으면 12 m 대에서 출발한다
    assert forecast["level_reference"]["applied_offset_latest_m"] == 10.41
    assert forecast["station"]["datum"]["shifts"][0]["check"] == "confirmed"
    # 이웃 지점(기준면 변경 없음)은 보정 기록이 '이력 없음'이다
    hupo = client.get("/api/v1/regions/nakdong_busan/gauge/hupo/forecast", params={"as_of": "2024-06-01", "horizon": 3}).json()
    assert hupo["level_reference"]["published_offset_m"] == 0.0 and hupo["level_reference"]["to_el_offset_m"] == pytest.approx(-0.985)
