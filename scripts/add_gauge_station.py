#!/usr/bin/env python3
"""설치본에 수위 관측소(지점) 하나를 더한다 — 호스트에서 실행(표준 라이브러리만, ``refresh_feeds.py`` 와 같은 폴더에 둔다).

왜 필요한가: 돌고 있는 설치본은 수위 자료를 사용자 사본(``backend/data/regions/<지역>/gauge/series.json``)에서 읽는다.
사본은 자료 갱신(``refresh_feeds.py``)을 한 번이라도 돌리면 생기고, 그 뒤로는 앱 묶음에 든 내장 자료보다 사본이 우선이다.
그래서 새 지점은 앱 묶음만 바꿔서는 보이지 않고 **사본에도 넣어야** 한다. 이 도구가 그 일을 한다 — WAMIS(또는 파일)에서
일 수위를 받아 API 의 올리기 입구로 넣고, 그 지점의 모델이 없으면 학습시키고, 전망이 나오는지 확인한다.
컨테이너·compose·포트는 건드리지 않고, 다른 지점의 자료와 모델도 그대로 둔다.

    # 금강1교(WAMIS 3008695)를 대청댐 지역에 — 설치 폴더에서
    python3 app/current/scripts/add_gauge_station.py --region geum_daecheong --code 3008695 --id 금강1교 \\
        --terrain dam_downstream --terrain-note "금강 본류 — 대청 조정지댐 하류"
    # 무엇을 할지만 보기(받아 보되 올리지 않는다)
    python3 app/current/scripts/add_gauge_station.py --region geum_daecheong --code 3008695 --id 금강1교 --dry-run
    # 시 단위 전망(…/forecast-hourly)도 쓰려면 시 수위를 함께 받는다(최근 DAYS 일, 예: 5년)
    python3 app/current/scripts/add_gauge_station.py --region geum_daecheong --code 3008695 --id 금강1교 --hourly-init 1800
    # 호스트도 바깥에 못 나가는 곳: 앱 묶음에 든 자료(2024-12-31 까지)로 넣는다. 그 뒤 날짜는 나중에 refresh_feeds.py 가 이어 받는다
    python3 app/current/scripts/add_gauge_station.py --region geum_daecheong --id 금강1교 \\
        --from-file app/current/regions/geum_daecheong/gauge/series.json

하는 일(순서대로):
  1. ``GET /regions/{지역}/gauge/stations`` 로 지금 지점 목록을 읽는다. 같은 WAMIS 코드가 다른 이름으로 이미 있으면 멈춘다.
  2. WAMIS 관측소 제원(이름·주소·좌표·영점표고)과 일 수위(기본 2015-01-01 ~ 어제)를 받는다. ``--from-file`` 이면 파일에서 읽는다.
  3. ``POST /regions/{지역}/gauge/{지점}/series`` 로 올린다(기본은 이어 붙이기 — 두 번 돌려도 같은 결과).
  4. 이 지점의 모델이나 평가 행이 없으면 ``POST /regions/{지역}/gauge/train`` 으로 **이 지점만** 학습한다(검증 구간에서 고르고
     시험 구간 오차를 찍는다). 이미 있으면 건너뛴다(``--train always`` 로 다시 학습).
  5. ``GET …/gauge/{지점}/forecast`` 로 전망과 값의 기준(``level_reference``)을 확인한다.
  6. ``--hourly-init DAYS`` 를 주면 WAMIS 시 수위를 최근 DAYS 일 받아 ``POST …/gauge/{지점}/hourly`` 로 올리고
     ``GET …/gauge/{지점}/forecast-hourly`` 를 확인한다. 이미 그만큼 있으면 끝의 이틀만 다시 받는다.

올린 뒤로는 매일 도는 ``refresh_feeds.py`` 가 이 지점도 함께 어제까지 받는다(WAMIS 코드가 있는 지점은 자동).
시 자료도 한 번 받아 두면 같은 도구가 이어 받는다. ``refresh_feeds.py --hourly-init`` 은 위성 위치와 연결된 지점만
새로 시작하므로, 수위계만 있는 지점의 시 자료는 이 도구의 ``--hourly-init`` 으로 시작한다.

종료 코드: 0 정상 · 1 올리기·학습·전망 확인·시 자료 가운데 실패 · 2 API 에 닿지 못함, 모르는 지역, 인자 문제 · 3 수위 자료를 받지 못함 · 4 다른 갱신 실행이 진행 중.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


def _load_sibling(name: str) -> Any:
    path = Path(__file__).resolve().with_name(name + ".py")
    if not path.is_file():
        sys.exit("이 도구는 같은 폴더의 %s.py 가 필요합니다(%s 없음)" % (name, path))
    spec = importlib.util.spec_from_file_location("watercast_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rf = _load_sibling("refresh_feeds")  # API·WAMIS 접근과 .env 읽기는 갱신 도구의 것을 그대로 쓴다

DEFAULT_START = dt.date(2015, 1, 1)
APPEND_OVERLAP_DAYS = 7
MIN_DAYS_HINT = 1200  # 학습 2년 + 검증 + 시험에 못 미치면 학습이 거절될 수 있다는 안내를 내는 길이
HOURLY_MAX_DAYS = 366 * 6  # 시 자료를 한 번에 받는 가장 긴 기간(API 의 collect-hourly 와 같은 한도)
HOURLY_FIT_DAYS = 37  # 시 단위 전망이 학습하는 데 필요한 길이. 이보다 짧으면 직전값 유지만 나온다
HOURLY_UPLOAD_ROWS = 50000
DATE_KEYS = ("date", "obs_date", "ymd")
VALUE_KEYS = ("water_level_m", "level", "wl", "value")
FILE_META_KEYS = ("name", "source", "source_code", "terrain", "terrain_note", "lat", "lon", "address", "river", "tm_xy")


def dms_to_deg(text: Any) -> Optional[float]:
    """WAMIS 좌표 '127-25-00'(도-분-초) → 십진 도. 이미 십진수면 그대로."""

    parts = re.findall(r"\d+(?:\.\d+)?", str(text or ""))
    if len(parts) == 3:
        deg, minute, second = (float(p) for p in parts)
        return round(deg + minute / 60.0 + second / 3600.0, 6)
    return rf.to_float(text)


def wamis_station_info(wamis: Any, code: str) -> Tuple[Dict[str, Any], str]:
    """관측소 제원(wl_obsinfo) → ({wamis_name, address, river, lat, lon, tm_xy, zero_elevation_el_m}, 오류)."""

    text, _complete, error = wamis.get("/wkw/wl_obsinfo?obscd=%s&output=json" % code)
    if text is None:
        return {}, error
    kv = dict(rf._KV.findall(text))
    if not kv.get("obsnm"):
        return {}, "WAMIS 에 코드 %s 인 수위관측소가 없음" % code
    tm_x, tm_y = rf.to_float(kv.get("tmx")), rf.to_float(kv.get("tmy"))
    info = {
        "wamis_name": kv["obsnm"].strip(),
        "address": (kv.get("addr") or "").strip() or None,
        "river": (kv.get("rivnm") or "").strip() or None,
        "lat": dms_to_deg(kv.get("lat")),
        "lon": dms_to_deg(kv.get("lon")),
        "tm_xy": [tm_x, tm_y] if tm_x is not None and tm_y is not None else None,
        "zero_elevation_el_m": rf.to_float(kv.get("gdt")),
    }
    return info, ""


def normalize_rows(rows: Any) -> Dict[str, float]:
    """행 목록 → {ISO 날짜: m}. 날짜·값 열 이름은 올리기 API 와 같은 것을 받고, 날짜는 YYYYMMDD 도 받는다. 빈 값·숫자 아닌 값은 버린다."""

    out: Dict[str, float] = {}
    for raw in rows or []:
        if not isinstance(raw, Mapping):
            continue
        row = {str(k).strip().lower(): v for k, v in raw.items() if k is not None}
        day_text = str(next((row[k] for k in DATE_KEYS if row.get(k) not in (None, "")), "")).strip()
        if re.fullmatch(r"\d{8}", day_text):
            day_text = "%s-%s-%s" % (day_text[:4], day_text[4:6], day_text[6:])
        day = rf.parse_day(day_text)
        value = rf.to_float(next((row[k] for k in VALUE_KEYS if row.get(k) not in (None, "")), None))
        if day is not None and value is not None:
            out[day.isoformat()] = value
    return out


def read_rows_file(path: Path, station_id: str, code: str) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """파일 → ({ISO 날짜: m}, 지점 메타). 지역 series.json · 올리기 본문({rows, station}) · 행 목록 JSON · CSV(date,water_level_m)."""

    raw = path.read_text(encoding="utf-8-sig")
    if raw.lstrip()[:1] not in ("{", "["):
        return normalize_rows(csv.DictReader(io.StringIO(raw))), {}
    doc = json.loads(raw)
    if isinstance(doc, list):
        return normalize_rows(doc), {}
    if isinstance(doc, dict) and isinstance(doc.get("series"), dict):
        declared = [s for s in doc.get("stations") or [] if isinstance(s, dict)]
        meta = next((s for s in declared if str(s.get("id")) == station_id), None)
        if meta is None and code:
            meta = next((s for s in declared if str(s.get("source_code") or "") == code), None)
        key = station_id if station_id in doc["series"] else str((meta or {}).get("id") or "")
        if key not in doc["series"]:
            raise ValueError("파일에 지점 %s 이(가) 없습니다(있는 지점: %s)" % (station_id, ", ".join(sorted(map(str, doc["series"]))) or "없음"))
        return normalize_rows(doc["series"][key]), {k: meta[k] for k in FILE_META_KEYS if meta and meta.get(k) not in (None, "")}
    if isinstance(doc, dict) and isinstance(doc.get("rows"), list):
        station = doc.get("station") if isinstance(doc.get("station"), dict) else {}
        return normalize_rows(doc["rows"]), {k: station[k] for k in FILE_META_KEYS if station.get(k) not in (None, "")}
    raise ValueError("알 수 없는 JSON 꼴입니다 — 지역 series.json, {rows, station}, 행 목록 가운데 하나여야 합니다")


def coverage(rows: Mapping[str, float]) -> Dict[str, Any]:
    """받은 구간의 빠진 날 수와 가장 긴 공백."""

    days = [dt.date.fromisoformat(d) for d in sorted(rows)]
    longest, longest_from = 0, None
    for prev, cur in zip(days, days[1:]):
        gap = (cur - prev).days - 1
        if gap > longest:
            longest, longest_from = gap, prev + dt.timedelta(days=1)
    span = (days[-1] - days[0]).days + 1
    return {"first": days[0], "last": days[-1], "n": len(days), "missing": span - len(days), "longest_gap": longest, "longest_gap_from": longest_from}


def as_list(payload: Any, *keys: str) -> List[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def evaluation_rows(api: Any, region_path: str, station_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    status, payload = api.call("GET", region_path + "/gauge/evaluation", timeout=120.0)
    if status != 200 or not isinstance(payload, dict):
        return [], {}
    rows = [r for r in payload.get("rows") or [] if isinstance(r, dict) and str(r.get("station_id")) == station_id]
    return sorted(rows, key=lambda r: r.get("horizon") or 0), payload


def print_evaluation(rows: List[Dict[str, Any]], payload: Mapping[str, Any]) -> None:
    split = payload.get("split") or {}
    rf.say("  평가(시험 구간 %s ~ %s — 학습·선택에 쓰지 않은 구간, 기준선은 직전값 유지)" % (split.get("test_start", "?"), split.get("test_end", "?")), always=True)
    for row in rows:
        rmse, base, skill = row.get("test_rmse"), row.get("persistence_test_rmse"), row.get("skill_vs_persistence")
        rf.say("    D+%-2s %-20s RMSE %s m · 직전값 유지 %s m · 개선 %s" % (
            row.get("horizon"), row.get("forecaster_id"),
            "%.4f" % rmse if isinstance(rmse, (int, float)) else "-",
            "%.4f" % base if isinstance(base, (int, float)) else "-",
            "%+.1f%%" % (100.0 * skill) if isinstance(skill, (int, float)) else "-"), always=True)


def _hour_key_day(key: Any) -> Optional[dt.date]:
    text = str(key or "")
    try:
        return dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except ValueError:
        return None


def hourly_init(api: Any, station_path: str, station_id: str, code: str, days: int) -> Optional[str]:
    """시 수위를 최근 ``days`` 일 받아 올리고 시 단위 전망을 확인한다. 문제가 있으면 그 설명을, 없으면 None 을 돌려준다.

    한 달이라도 못 받으면 아무것도 올리지 않는다(중간이 빈 채로 올라가면 다음 실행이 그 달을 다시 받지 않기 때문).
    """

    if not code:
        return "시 자료는 WAMIS 코드가 있어야 받습니다(--code 를 주거나 지점 메타에 source_code 가 있어야 함)"
    today = rf.today_kst()
    wanted = today - dt.timedelta(days=days)
    status, current = api.call("GET", station_path + "/hourly?with_eval=false", timeout=120.0)
    period = (current.get("period") or [None, None]) if status == 200 and isinstance(current, dict) and current.get("available") else [None, None]
    first, last = _hour_key_day(period[0]), _hour_key_day(period[-1])
    if first and last and first <= wanted + dt.timedelta(days=1):
        start = last - dt.timedelta(days=2)
        rf.say("  시 자료가 이미 있습니다(%s ~ %s, %s시간) — 끝의 이틀만 다시 받습니다." % (period[0], period[-1], current.get("n_hours")), always=True)
    else:
        start = wanted
    try:
        rows, failures = rf.wamis_hourly(rf.Wamis(), code, start, today)
    except rf.WamisDown as exc:
        return "시 자료를 받지 못했습니다: %s" % exc
    if failures:
        return "시 자료 %d개 달을 받지 못해 올리지 않았습니다(%s) — 같은 명령을 다시 실행하세요" % (len(failures), "; ".join(failures[:3]))
    horizon = today.strftime("%Y%m%d") + "24"  # 오늘 24시 뒤의 시각은 관측일 수 없다
    rows = {key: value for key, value in rows.items() if key <= horizon}
    if not rows:
        return "받은 시 자료가 없습니다(WAMIS %s, %s ~ %s) — 시 자료를 내지 않는 관측소일 수 있습니다" % (code, start, today)
    keys = sorted(rows)
    after: Any = None
    for index in range(0, len(keys), HOURLY_UPLOAD_ROWS):
        part = [[key, rows[key]] for key in keys[index:index + HOURLY_UPLOAD_ROWS]]
        status, result = api.call("POST", station_path + "/hourly", {"rows": part, "code": code}, timeout=600.0)
        if status != 200:
            return "시 자료 올리기 HTTP %s: %s" % (status, rf.api_error(result))
        after = result.get("period") if isinstance(result, dict) else None
    rf.say("  시 자료 올림: %s ~ %s, 이번에 %d시간%s" % (keys[0], keys[-1], len(keys), " (지금 %s ~ %s)" % (after[0], after[-1]) if after else ""), always=True)
    status, forecast = api.call("GET", station_path + "/forecast-hourly?horizon_hours=24", timeout=300.0)
    if status != 200:
        return "시 단위 전망 조회 HTTP %s: %s" % (status, rf.api_error(forecast))
    steps = {s.get("horizon_hours"): s for s in forecast.get("steps") or [] if isinstance(s, dict)}
    rf.say("  시 단위 전망: 원점 %s 수위 %s m%s" % (forecast.get("as_of"), forecast.get("origin_level_m"), "".join(
        " · +%d시간 %.3f m" % (h, steps[h]["forecast_m"]) for h in (1, 24) if h in steps and isinstance(steps[h].get("forecast_m"), (int, float)))), always=True)
    if any(s.get("method") == "persistence" for s in steps.values()):
        rf.say("  [주의] 시 자료가 짧아 시 단위 전망이 직전값 유지로 나옵니다 — 학습에는 %d일쯤 필요합니다(--hourly-init 을 늘려 다시 실행)." % HOURLY_FIT_DAYS, always=True)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WATERCAST 설치본에 수위 관측소(지점) 하나를 더한다(호스트에서 실행)")
    parser.add_argument("--region", required=True, help="지역 id (예: geum_daecheong)")
    parser.add_argument("--id", required=True, dest="station_id", help="지점 id — API 경로에 쓰는 이름(예: 금강1교)")
    parser.add_argument("--code", help="WAMIS 수위관측소 코드 7자리(예: 3008695). --from-file 을 쓰면 생략할 수 있다(파일의 지점 메타에서 읽는다)")
    parser.add_argument("--name", help="표시 이름. 기본은 지점 id")
    parser.add_argument("--terrain", help="지형 분류 — reservoir · mainstem · dam_downstream · tributary · estuary · mainstem_tidal (평가표의 지형별 집계에 쓰인다)")
    parser.add_argument("--terrain-note", help="지점 설명 한 줄")
    parser.add_argument("--start", type=dt.date.fromisoformat, help="이 날부터 받는다(YYYY-MM-DD). 새 지점 기본 %s, 이미 있는 지점은 자료 끝 - %d일" % (DEFAULT_START, APPEND_OVERLAP_DAYS))
    parser.add_argument("--until", type=dt.date.fromisoformat, help="이 날까지(YYYY-MM-DD). 기본·최대 어제(KST) — 오늘 일 평균은 아직 덜 찬 값이라 받지 않는다")
    parser.add_argument("--from-file", help="WAMIS 대신 이 파일의 수위를 올린다 — 지역 series.json · {rows, station} JSON · 행 목록 JSON · CSV(date,water_level_m)")
    parser.add_argument("--replace", action="store_true", help="이 지점의 기존 시계열을 버리고 이번에 받은 것만 남긴다(기본은 이어 붙이기)")
    parser.add_argument("--train", choices=("auto", "always", "never"), default="auto", help="auto: 이 지점의 모델·평가 행이 없을 때만 학습(기본) · always: 다시 학습 · never: 학습하지 않음")
    parser.add_argument("--train-timeout", type=float, default=1800.0, metavar="SEC", help="학습 응답을 기다리는 시간(초). 기본 1800")
    parser.add_argument("--hourly-init", type=int, default=0, metavar="DAYS", help="시 단위 전망용 WAMIS 시 수위도 최근 DAYS 일을 받아 올린다(%d일 미만이면 직전값 유지만 나온다, 최대 %d). "
                        "이미 그만큼 있으면 끝의 이틀만 다시 받는다. 기본 0 = 받지 않음" % (HOURLY_FIT_DAYS, HOURLY_MAX_DAYS))
    parser.add_argument("--api", help="설치본 API 주소. 기본 http://127.0.0.1:<.env 의 WATERCAST_API_PORT, 없으면 %s>" % rf.DEFAULT_PORT)
    parser.add_argument("--env-file", help=".env 경로(WATERCAST_API_PORT). 기본은 설치 폴더의 .env")
    parser.add_argument("--dry-run", action="store_true", help="받아 보고 무엇을 올릴지만 보여 준다(올리지도 학습하지도 않는다)")
    args = parser.parse_args(argv)

    station_id = args.station_id.strip()
    if not station_id or len(station_id) > 80 or "/" in station_id or "\\" in station_id:
        parser.error("--id 는 1~80자이고 경로 구분자를 넣을 수 없습니다")
    code = (args.code or "").strip()
    if code and not re.fullmatch(r"\d{7}", code):
        parser.error("--code 는 WAMIS 수위관측소 코드 7자리 숫자입니다")
    if not code and not args.from_file:
        parser.error("--code(WAMIS 코드)나 --from-file 가운데 하나는 있어야 합니다")
    if not 0 <= args.hourly_init <= HOURLY_MAX_DAYS:
        parser.error("--hourly-init 은 0 ~ %d 일입니다" % HOURLY_MAX_DAYS)
    yesterday = rf.today_kst() - dt.timedelta(days=1)
    until = min(args.until or yesterday, yesterday)

    env_values, _env_path = rf.read_env_file(rf.env_candidates(args.env_file))
    port = os.environ.get("WATERCAST_API_PORT") or env_values.get("WATERCAST_API_PORT") or rf.DEFAULT_PORT
    api = rf.Api(args.api or os.environ.get("WATERCAST_API") or "http://127.0.0.1:%s" % port)
    region_path = "/api/v1/regions/%s" % rf.quote(args.region)
    station_path = "%s/gauge/%s" % (region_path, rf.quote(station_id))
    rf.say("[%s] WATERCAST 지점 추가 — API %s · 지역 %s · 지점 %s%s" % (
        dt.datetime.now(rf.KST).strftime("%Y-%m-%d %H:%M KST"), api.base, args.region, station_id, " (WAMIS %s)" % code if code else ""), always=True)

    try:
        # 1. 지금 지점 목록 ----------------------------------------------------
        status, payload = api.call("GET", region_path + "/gauge/stations", timeout=120.0)
        if status == 404:
            _s, listing = api.call("GET", "/api/v1/regions", timeout=120.0)
            known = [str(item.get("id")) for item in as_list(listing, "items", "regions") if isinstance(item, dict)]
            rf.warn("[실패] 모르는 지역: %s (있는 지역: %s)" % (args.region, ", ".join(known) or "없음"))
            return 2
        if status != 200:
            raise rf.ApiDown("지점 목록 HTTP %s: %s" % (status, rf.api_error(payload)))
        stations = [s for s in as_list(payload, "stations", "items") if isinstance(s, dict)]
        existing = next((s for s in stations if str(s.get("id")) == station_id), None)
        if code:
            clash = next((s for s in stations if str(s.get("source_code") or "") == code and str(s.get("id")) != station_id), None)
            if clash is not None:
                rf.warn("[실패] WAMIS %s 는 이 지역에 이미 '%s' 지점으로 있습니다. 같은 관측소를 두 이름으로 넣지 않습니다 — --id %s 로 다시 실행하세요." % (code, clash.get("id"), clash.get("id")))
                return 2
        if existing is not None and code and str(existing.get("source_code") or "") not in ("", code):
            rf.warn("[실패] 지점 '%s' 는 이미 있고 원천 코드가 다릅니다(지금 %s, 요청 %s). 다른 --id 를 쓰세요." % (station_id, existing.get("source_code"), code))
            return 2
        rf.say("  지금 지점 %d개: %s" % (len(stations), ", ".join(str(s.get("id")) for s in stations) or "없음"))
        if existing is not None:
            rf.say("  '%s' 는 이미 있습니다(%s ~ %s, %s일) — %s" % (
                station_id, (existing.get("period") or ["?", "?"])[0], (existing.get("period") or ["?", "?"])[-1], existing.get("n_days"),
                "기존 시계열을 버리고 새로 채웁니다" if args.replace else "이어 붙입니다"), always=True)

        # 2. 수위 자료와 지점 메타 ----------------------------------------------
        info: Dict[str, Any] = {}
        file_meta: Dict[str, Any] = {}
        if args.from_file:
            try:
                rows, file_meta = read_rows_file(Path(args.from_file), station_id, code)
            except (OSError, ValueError) as exc:
                rf.warn("[실패] 파일을 읽지 못했습니다(%s): %s" % (args.from_file, exc))
                return 3
            code = code or (str(file_meta.get("source_code") or "") if re.fullmatch(r"\d{7}", str(file_meta.get("source_code") or "")) else "")
            if args.start or args.until:
                lo = (args.start or dt.date.min).isoformat()
                rows = {day: value for day, value in rows.items() if lo <= day <= until.isoformat()}
            source_note = "파일 %s" % args.from_file
        else:
            last = rf.parse_day((existing.get("period") or [None, None])[-1]) if existing is not None else None
            start = args.start or (last - dt.timedelta(days=APPEND_OVERLAP_DAYS) if last and not args.replace else DEFAULT_START)
            wamis = rf.Wamis()
            try:
                info, info_error = wamis_station_info(wamis, code)
                if not info:
                    rf.warn("[실패] WAMIS 관측소 제원을 받지 못했습니다: %s" % info_error)
                    return 3
                rf.say("  WAMIS 제원: %s · %s · 영점표고 %s" % (info["wamis_name"], info.get("address") or "주소 없음",
                       "EL.%s m" % info["zero_elevation_el_m"] if info.get("zero_elevation_el_m") is not None else "없음"), always=True)
                rows, failures = ({}, []) if start > until else rf.wamis_daily(wamis, code, start, until)
            except rf.WamisDown as exc:
                rf.warn("[실패] %s — 바깥이 막힌 곳이면 --from-file 로 넣으세요(도움말 참고)." % exc)
                return 3
            rows = {day: value for day, value in rows.items() if start.isoformat() <= day <= until.isoformat()}
            for failure in failures:
                rf.warn("  [주의] 못 받은 구간 %s — 다시 실행하면 이어 받습니다" % failure)
            source_note = "WAMIS %s, %s ~ %s 요청" % (code, start, until)
        if not rows:
            if existing is not None and not args.replace and not args.from_file:
                rf.say("  새로 받을 수위가 없습니다(이미 %s 까지 있음)." % (existing.get("period") or ["?", "?"])[-1], always=True)
            else:
                rf.warn("[실패] 올릴 수위가 한 건도 없습니다(%s)." % source_note)
                return 3
        cover = coverage(rows) if rows else None
        if cover:
            rf.say("  받은 수위: %s ~ %s, %d일 (빠진 날 %d일%s) · %s" % (
                cover["first"], cover["last"], cover["n"], cover["missing"],
                ", 가장 긴 공백 %d일(%s 부터)" % (cover["longest_gap"], cover["longest_gap_from"]) if cover["longest_gap"] else "", source_note), always=True)
            if existing is None and cover["n"] < MIN_DAYS_HINT:
                rf.say("  [주의] 자료가 %d일뿐입니다. 학습에는 학습 2년 + 검증 + 시험 구간이 필요해, 짧으면 학습이 거절될 수 있습니다." % cover["n"], always=True)

        meta: Dict[str, Any] = dict(file_meta)
        meta.update({k: info[k] for k in ("address", "river", "lat", "lon", "tm_xy") if info.get(k) is not None})
        if code:
            meta.update(source="WAMIS", source_code=code)
        if existing is None:
            meta.setdefault("name", station_id)
        for key, value in (("name", args.name), ("terrain", args.terrain), ("terrain_note", args.terrain_note)):
            if value:
                meta[key] = value

        if args.dry_run:
            rf.say("\n[미리 보기] 올리지 않았습니다. 실제로 하면: 수위 %d일을 %s → %s" % (
                cover["n"] if cover else 0, "새 지점으로 올림" if existing is None else ("바꿔 넣음" if args.replace else "이어 붙임"),
                {"auto": "모델이 없으면 학습", "always": "학습", "never": "학습 안 함"}[args.train]), always=True)
            rf.say("  지점 메타: %s" % json.dumps(meta, ensure_ascii=False), always=True)
            if args.hourly_init:
                rf.say("  시 자료: WAMIS 시 수위 최근 %d일을 받아 올림(이미 그만큼 있으면 끝의 이틀만)" % args.hourly_init, always=True)
            return 0

        lock = rf.acquire_lock("watercast_refresh_feeds_%s.lock" % re.sub(r"\W+", "_", api.base))
        if lock is None:
            rf.warn("[중단] 자료 갱신(refresh_feeds.py)이 진행 중입니다. 끝난 뒤 다시 실행하세요.")
            return 4

        # 3. 올리기 --------------------------------------------------------------
        if rows:
            body = {"rows": [{"date": day, "water_level_m": rows[day]} for day in sorted(rows)], "replace": bool(args.replace), "station": meta}
            status, result = api.call("POST", station_path + "/series", body, timeout=600.0)
            if status != 200:
                rf.warn("[실패] 올리기 HTTP %s: %s" % (status, rf.api_error(result)))
                return 1
            period = result.get("period") or ["?", "?"]
            rf.say("  올림: %s ~ %s, %s일" % (period[0], period[-1], result.get("n_days")), always=True)

        # 4. 학습 ----------------------------------------------------------------
        problems: List[str] = []
        eval_rows, eval_payload = evaluation_rows(api, region_path, station_id)
        model_status, _model = api.call("GET", station_path + "/model", timeout=120.0)
        have_model = model_status == 200 and bool(eval_rows)
        if args.train == "always" or (args.train == "auto" and not have_model):
            rf.say("  학습 중 — 이 지점만, 검증 구간에서 모델을 고릅니다(보통 1분 안쪽)…", always=True)
            status, result = api.call("POST", region_path + "/gauge/train", {"stations": [station_id]}, timeout=args.train_timeout)
            failed = (result.get("failures") or {}).get(station_id) if isinstance(result, dict) else None
            if status != 200 or failed:
                problems.append("학습 실패(HTTP %s): %s" % (status, failed or rf.api_error(result)))
            else:
                eval_rows, eval_payload = evaluation_rows(api, region_path, station_id)
                rf.say("  학습 끝 — 지역 평가표 %s지점 %s칸" % (eval_payload.get("n_stations", "?"), eval_payload.get("cells_total", "?")), always=True)
        elif have_model:
            rf.say("  이 지점의 모델이 이미 있어 학습은 건너뜁니다(다시 학습하려면 --train always).", always=True)
        else:
            rf.say("  학습하지 않았습니다(--train never) — 전망은 학습 뒤에 나옵니다: POST %s/gauge/train" % region_path, always=True)
        if eval_rows:
            print_evaluation(eval_rows, eval_payload)

        # 5. 전망 확인 -----------------------------------------------------------
        status, forecast = api.call("GET", station_path + "/forecast", timeout=300.0)
        if status != 200:
            if args.train != "never" or have_model:
                problems.append("전망 조회 HTTP %s: %s" % (status, rf.api_error(forecast)))
        else:
            steps = {s.get("horizon"): s for s in forecast.get("steps") or [] if isinstance(s, dict)}
            rf.say("  전망: 기준일 %s 수위 %s m%s" % (forecast.get("as_of"), forecast.get("origin_level_m"), "".join(
                " · D+%d %.4f m" % (h, steps[h]["forecast_m"]) for h in (1, 7, 30) if h in steps and isinstance(steps[h].get("forecast_m"), (int, float)))), always=True)
            fallback = forecast.get("fallback") or {}
            if fallback.get("applied"):
                rf.say("  [주의] 전망 %s칸은 고른 모델 대신 차순위 모델로 계산됐습니다(%s). 기상 자료가 뒤처진 탓이면 refresh_feeds.py 로 기상을 갱신하면 풀립니다." % (
                    fallback.get("n_steps"), ", ".join(fallback.get("reasons") or []) or "사유 미상"), always=True)
            reference = forecast.get("level_reference") or {}
            offset = reference.get("to_el_offset_m")
            if offset is not None:
                rf.say("  값의 기준: %s — 해발(EL.m) = 값 %+.3f" % (reference.get("kind"), offset), always=True)
            else:
                zero = info.get("zero_elevation_el_m")
                rf.say("  [주의] 이 설치본에는 이 지점의 기준면 설정이 없어 응답의 level_reference 가 unknown 입니다. 값은 WAMIS 발표값 그대로입니다.%s"
                       " 설정은 앱 묶음의 regions/%s/gauge/datum.json 에 들어 있어야 응답에 나옵니다." % (
                           " WAMIS 영점표고는 EL.%s m 이므로 수위표 읽음값이면 해발 = 값 + %s." % (zero, zero) if zero is not None else "", args.region), always=True)
        # 6. 시 자료(요청했을 때만) ------------------------------------------------
        if args.hourly_init:
            problem = hourly_init(api, station_path, station_id, code, args.hourly_init)
            if problem:
                problems.append(problem)

        status, feeds = api.call("GET", "/api/v1/feeds?gauge_only=true", timeout=300.0)
        if status == 200 and isinstance(feeds, dict):
            block = next((r for r in feeds.get("regions") or [] if r.get("region_id") == args.region), {})
            tracked = next((s for s in (block.get("gauge") or {}).get("stations") or [] if str(s.get("id")) == station_id), None)
            if tracked is not None and re.fullmatch(r"\d{7}", str(tracked.get("source_code") or "")):
                rf.say("  매일 갱신: refresh_feeds.py 가 이 지점도 함께 받습니다(지금 자료 끝 %s)." % tracked.get("last_observed"), always=True)
            elif tracked is not None:
                rf.say("  [주의] WAMIS 코드가 없는 지점이라 refresh_feeds.py 가 이어 받지 못합니다 — 새 자료는 같은 명령(--from-file)으로 올리세요.", always=True)
    except rf.ApiDown as exc:
        rf.warn("[실패] 설치본 API(%s)에 닿지 못했습니다: %s" % (api.base, exc))
        rf.warn("       ./status.sh 로 컨테이너가 떠 있는지, .env 의 WATERCAST_API_PORT 가 맞는지 확인하세요(다르면 --api 로 지정).")
        return 2

    if problems:
        for problem in problems:
            rf.warn("[실패] " + problem)
        rf.say("\n[일부 실패] 일 수위는 올라갔습니다. 위 [실패] 줄을 확인한 뒤 같은 명령을 다시 실행하면 이어서 합니다.", always=True)
        return 1
    rf.say("\n[완료] 조회: GET %s/api/v1/regions/%s/gauge/%s/forecast%s" % (
        api.base, args.region, code or station_id, " (지점 id '%s' 로 불러도 같은 응답)" % station_id if code else ""), always=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
