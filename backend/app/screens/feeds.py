"""자료 최신 상태·호스트 수집분 올리기·장면 전망 파일 다시 만들기(2026-12-04).

수위 전망은 '수위 자료가 있는 마지막 날'에서 출발한다. 설치 패키지에 든 자료는 2024-12-31 까지이고, 현장 운영서버처럼
컨테이너에서 바깥으로 나가는 길이 막힌 곳에서는 수집 잡(``POST …/gauge/collect`` 등)이 한 건도 받지 못한다. 그래서

- ``GET  /feeds/outbound``                 : 이 서버(컨테이너)가 WAMIS·공공데이터포털에 닿는지 지금 확인.
- ``GET  /feeds`` · ``GET /regions/{id}/feeds`` : 수위·기상·댐·시 자료가 어디까지 있고 얼마나 뒤처졌는지, 기준면 보정이 어떻게
  걸렸는지, 다시 만들어야 할 장면 전망 파일이 몇 개인지 한 번에.
- ``POST /regions/{id}/weather/daily``     : 호스트에서 받은 기상청 ASOS 일 관측 올리기(수집 잡과 같은 파일·같은 병합 규칙).
- ``POST /regions/{id}/dam/daily``         : 호스트에서 받은 댐 운영 일자료 올리기.
- ``POST /scenes/level-forecast/refresh``  : 장면 폴더의 ``level_forecast.json`` 을 지금 자료로 다시 만들기(없으면 새로).

수위 일·시 자료를 올리는 입구는 수위계 라우터(``POST /regions/{id}/gauge/{station}/series``)와 ``gauge_hourly``
(``POST /regions/{id}/gauge/{station}/hourly``)에 있다. 호스트 쪽에서 이 입구들을 차례로 부르는 도구가
``scripts/refresh_feeds.py`` 다(표준 라이브러리만 쓰므로 설치 폴더의 ``app/current/scripts/`` 에서 바로 실행).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from .. import outbound
from ..gauge.datum import level_reference, suspect_steps
from ..gauge.hourly import load_hourly
from ..gauge.regions import RegionError, RegionNotFoundError, RegionRegistry
from ..gauge.service import DATA_STALE_DAYS_DEFAULT, WEATHER_STALE_DAYS_DEFAULT, _env_days, _today_kst
from ..gauge.training import load_artifacts
from .exog_feeds import DAM_FIELDS, store_dam_rows
from .gauge_hourly import _station_file
from .weather_collect import PROVIDER_ASOS, PROVIDER_SAMPLE, load_weather_script, store_weather_rows

router = APIRouter(tags=["feeds"])

REFRESH_TOOL_KO = "호스트에서 `python3 app/current/scripts/refresh_feeds.py` (저장소에서는 `python3 scripts/refresh_feeds.py`)"
SUSPECT_LOOKBACK_DAYS = 800  # 설정에 없는 수준 이동을 찾는 범위 — 두 번의 해 바뀜(기준면 변경은 1월 1일에 몰린다)을 덮는다


def _regions(request: Request) -> RegionRegistry:
    return request.app.state.regions


def _region_or_404(request: Request, region_id: str):
    try:
        return _regions(request).get(region_id)
    except RegionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"unknown region {region_id!r}") from exc


def _kma_key_configured() -> bool:
    return bool(os.getenv("KMA_API_KEY", "").strip())


def _day(value: Any) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _age(today: dt.date, last: Any) -> int | None:
    day = _day(last)
    return (today - day).days if day is not None else None


# ── 바깥 연결 ───────────────────────────────────────────────────────────────────


@router.get(
    "/feeds/outbound",
    summary="Can this server (container) reach WAMIS and the KMA open-data portal right now?",
    description=(
        "수집 잡이 쓰는 두 곳(WAMIS `www.wamis.go.kr:8080`, 공공데이터포털 `apis.data.go.kr:443`)에 TCP 로 닿는지 지금 확인한다"
        "(캐시 없이 새로, 대상마다 최대 몇 초). `all_reachable=false` 면 이 서버에서 거는 수집 잡은 받지 못하므로 `hint_ko` 대로 "
        "호스트에서 받아 올린다. 컨테이너 안에서 본 결과다 — 호스트는 되는데 컨테이너만 안 되는 환경(docker bridge 에서 바깥 차단)을 가려낸다."
    ),
)
async def feeds_outbound() -> dict[str, Any]:
    def work() -> list[dict[str, Any]]:
        return [outbound.probe(name, use_cache=False) for name in outbound.TARGETS]

    targets = await run_in_threadpool(work)
    ok = all(t["reachable"] for t in targets)
    return {
        "all_reachable": ok,
        "targets": targets,
        "kma_key_configured": _kma_key_configured(),
        "hint_ko": None if ok else outbound.HINT_KO,
        "note_ko": "reachable 은 TCP 연결 성공 여부다(응답 내용·인증키 유효성은 보지 않는다).",
    }


# ── 자료 상태 ───────────────────────────────────────────────────────────────────


def _datum_block(info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not info:
        return None
    ref = level_reference(info)
    reference = dict(info.get("reference") or {})
    expected = None
    if ref["kind"] == "staff_gauge":
        current = reference.get("zero_elevation_current_el_m", reference.get("zero_elevation_el_m"))
        expected = float(current) if isinstance(current, (int, float)) else None
    return {
        "kind": ref["kind"],
        "to_el_offset_m": ref["to_el_offset_m"],
        "published_offset_m": ref["published_offset_m"],
        "applied_offset_latest_m": ref["applied_offset_latest_m"],
        # 지금 WAMIS wl_obsinfo 의 영점표고(gdt)가 이 값이어야 한다 — 다르면 기준면이 또 바뀐 것(갱신 도구가 견줘 경고한다)
        "expected_zero_elevation_el_m": expected,
        "n_corrected": int(info.get("n_corrected") or 0),
        "shifts": [
            {k: s.get(k) for k in ("effective_from", "offset_m", "estimated", "applied", "check", "observed_step_m")}
            for s in info.get("shifts") or []
        ],
        "note_ko": ref["note_ko"],
    }


def _selected_models(artifact: dict[str, Any] | None, uses_weather) -> dict[str, Any] | None:
    if not artifact:
        return None
    by_horizon = {str(h): str(block.get("forecaster_id")) for h, block in (artifact.get("horizons") or {}).items()}
    counts: dict[str, int] = {}
    for fid in by_horizon.values():
        counts[fid] = counts.get(fid, 0) + 1
    weather_h = sorted(int(h) for h, fid in by_horizon.items() if uses_weather(fid))
    return {
        "trained_at": artifact.get("trained_at"),
        "series_period": artifact.get("series_period"),
        "by_forecaster": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "n_horizons": len(by_horizon),
        "n_weather_horizons": len(weather_h),
        "weather_horizons": weather_h,
    }


def region_feed_status(state: Any, region_id: str, *, detail: bool) -> dict[str, Any]:
    """한 지역의 자료 최신 상태. ``detail=False`` 는 학습 산출물(지점당 ~3 MB)과 수준 이동 탐색을 건너뛴 가벼운 판."""

    registry: RegionRegistry = state.regions
    service = state.gauge_service
    record = registry.get(region_id)
    today = _today_kst()
    expected = today - dt.timedelta(days=1)
    data_stale_after = _env_days("GAUGE_DATA_STALE_DAYS", DATA_STALE_DAYS_DEFAULT)
    weather_stale_after = _env_days("GAUGE_WEATHER_STALE_DAYS", WEATHER_STALE_DAYS_DEFAULT)
    problems: list[str] = []
    actions: list[str] = []
    notes: list[str] = []  # 알아 둘 것 — ok 판정에는 넣지 않는다
    links = record.satellite_links()

    # 수위
    stations: list[dict[str, Any]] = []
    weather_users: list[str] = []
    gauge: dict[str, Any] = {"available": False, "n_stations": 0, "stale_after_days": data_stale_after, "stations": stations}
    series_set = None
    if record.gauge_available:
        try:
            series_set = registry.load_series(region_id)
        except (RegionError, OSError, ValueError) as exc:
            problems.append(f"수위 자료를 읽지 못했습니다: {exc}")
    if series_set is not None:
        try:
            art_dir, art_origin = service.active_artifacts(region_id)
        except Exception:  # noqa: BLE001
            art_dir, art_origin = None, None
        artifacts: dict[str, dict[str, Any]] = {}
        trained: set[str] = set()
        if art_dir is not None:
            if detail:
                artifacts = load_artifacts(art_dir)
                trained = set(artifacts)
            else:
                try:
                    evaluation = json.loads((art_dir / "evaluation.json").read_text(encoding="utf-8"))
                    trained = {str(r.get("station_id")) for r in evaluation.get("rows") or []}
                except (OSError, ValueError):
                    trained = set()
        since = (today - dt.timedelta(days=SUSPECT_LOOKBACK_DAYS)).isoformat()
        for st in series_set.stations:
            last = (st.period or [None, None])[1]
            age = _age(today, last)
            item: dict[str, Any] = {
                "id": st.id, "name": st.name, "source": st.source, "source_code": st.source_code,
                "satellite_location": st.satellite_location, "forecast_station": st.id in links,
                "period": list(st.period) if st.period else None, "n_days": st.n_days,
                "last_observed": last, "age_days": age,
                "behind_days": max(0, (expected - _day(last)).days) if _day(last) else None,
                "stale": age is None or age > data_stale_after,
                "has_model": st.id in trained,
                "datum": _datum_block(st.datum),
            }
            hourly = load_hourly(_station_file(registry, region_id, st.id))
            item["hourly"] = (
                {"available": True, "n_hours": int(hourly.get("n") or 0), "period": hourly.get("period"), "updated_at": hourly.get("updated_at")}
                if hourly else {"available": False, "n_hours": 0, "period": None, "updated_at": None}
            )
            if detail:
                models = _selected_models(artifacts.get(st.id), service._uses_weather)
                item["selected_models"] = models
                if models and models["n_weather_horizons"]:
                    weather_users.append(st.id)
                found = suspect_steps(series_set.raw_rows.get(st.id) or [], since=since)
                item["suspect_steps"] = found
                for step in found:
                    problems.append(
                        f"{st.name}: 설정에 없는 수준 이동 의심 — {step['date']} 에 {step['step_m']:+.2f} m (이후 {step['days_after']}일 유지). "
                        "기준면 변경이면 gauge/datum.json 에 적어야 전망이 맞습니다(시 자료·이웃 지점으로 확인)."
                    )
            for shift in (item["datum"] or {}).get("shifts") or []:
                if shift.get("check") == "unverified":
                    notes.append(
                        f"{st.name}: 기준면 변경 {shift['effective_from']} ({shift['offset_m']:+.2f} m) 은 변경 앞뒤 자료가 3일씩 모이지 않아 "
                        "자료로 확인하지 못했고, 설정대로 보정했습니다 — 이미 보정한 값을 올렸다면 두 번 빼게 되니 발표값 그대로 올리세요."
                    )
            stations.append(item)
        lasts = sorted(s["last_observed"] for s in stations if s["last_observed"])
        focus = [s for s in stations if s["forecast_station"]] or stations
        n_stale = sum(1 for s in focus if s["stale"])
        gauge.update(
            available=True, n_stations=len(stations), n_forecast_stations=sum(1 for s in stations if s["forecast_station"]),
            artifacts_origin=art_origin, n_with_model=sum(1 for s in stations if s["has_model"]),
            last_observed_min=lasts[0] if lasts else None, last_observed_max=lasts[-1] if lasts else None,
            stale=bool(n_stale), n_stale=n_stale, stale_scope="forecast_stations" if any(s["forecast_station"] for s in stations) else "all_stations",
        )
        if n_stale:
            oldest = min((s["last_observed"] for s in focus if s["stale"] and s["last_observed"]), default=None)
            problems.append(
                f"수위 자료가 뒤처졌습니다 — {n_stale}개 지점, 가장 오래된 것이 {oldest} 까지(오늘 {today.isoformat()}). "
                "전망은 요청한 날이 아니라 자료 마지막 날에서 출발합니다(as_of_clamped=true)."
            )
            actions.append(f"수위 갱신: {REFRESH_TOOL_KO} — 또는 POST /regions/{region_id}/gauge/collect (이 서버가 바깥에 닿을 때), POST /regions/{region_id}/gauge/{{station}}/series (직접 올리기)")

    # 기상
    weather_rows, weather_meta = registry.weather_document(region_id)
    manifest_weather = dict(record.manifest.get("weather") or {})
    provider = weather_meta.get("provider") or manifest_weather.get("provider")
    weather_last = str(weather_rows[-1].get("date"))[:10] if weather_rows else None
    weather_age = _age(today, weather_last)
    weather = {
        "available": bool(weather_rows),
        "provider": provider,
        "synthetic": provider == PROVIDER_SAMPLE,
        "station_id": str(weather_meta.get("station_id") or manifest_weather.get("station_id") or "") or None,
        "station_name": weather_meta.get("station_name") or manifest_weather.get("station_name"),
        "period": [str(weather_rows[0].get("date"))[:10], weather_last] if weather_rows else None,
        "n_days": len(weather_rows),
        "last_observed": weather_last,
        "age_days": weather_age,
        "stale_after_days": weather_stale_after,
        # 기상청 일 관측은 전날(D-1)치까지 나온다 — 수위 자료 끝보다 이만큼 넘게 뒤처지면 기상을 쓰는 모델을 대체한다
        "stale": bool(weather_rows) and weather_age is not None and weather_age - 1 > weather_stale_after,
        "used_by": weather_users if detail else None,
        "kma_key_configured": _kma_key_configured(),
    }
    if weather["synthetic"]:
        problems.append("기상 파일이 합성 샘플입니다 — 실측이 아니므로 기상을 쓰는 모델의 전망 근거가 되지 못합니다.")
    if weather["stale"]:
        who = f"(지점 {', '.join(weather_users)})" if weather_users else ""
        problems.append(
            f"기상 자료가 {weather_last} 까지입니다 — 기상을 쓰는 모델{who}은 그 뒤 출발일에서 기상을 쓰지 않는 검증 차순위 모델로 "
            "대체됩니다(응답 fallback.reasons=weather_stale)."
        )
        actions.append(
            f"기상 갱신: {REFRESH_TOOL_KO} (.env 의 KMA_API_KEY 필요) — 또는 POST /regions/{region_id}/weather/collect (이 서버가 바깥에 닿을 때), "
            f"POST /regions/{region_id}/weather/daily (직접 올리기)"
        )

    # 댐
    dam_rows, dam_meta = registry.load_dam_rows(region_id)
    manifest_dam = dict(record.manifest.get("dam") or {})
    dam_last = str(dam_rows[-1].get("date"))[:10] if dam_rows else None
    dam = {
        "available": bool(dam_rows),
        "dam_code": dam_meta.get("dam_code") or manifest_dam.get("code"),
        "dam_name": dam_meta.get("dam_name") or manifest_dam.get("name"),
        "period": [str(dam_rows[0].get("date"))[:10], dam_last] if dam_rows else None,
        "last_observed": dam_last,
        "age_days": _age(today, dam_last),
        "note_ko": "댐 운영 자료는 예측기 ridge_arx_season 의 입력이다 — 지금 고른 모델에는 쓰이지 않으므로 없어도 전망에 지장이 없다.",
    }

    # 장면 전망 파일
    scenes: dict[str, Any] = {"n": 0, "n_fresh": 0, "n_need_refresh": 0, "n_skipped": 0, "items": []}
    jobs = getattr(state, "scene_pipeline", None)
    if jobs is not None and hasattr(jobs, "refresh_level_forecasts"):
        plan = jobs.refresh_level_forecasts(region_id=region_id, dry_run=True)
        need = [i for i in plan["items"] if i["action"] in ("would_refresh", "would_create")]
        scenes.update(
            n=plan["n_scenes"], n_fresh=plan["n_fresh"], n_need_refresh=len(need), n_skipped=plan["n_skipped"],
            items=[{k: i.get(k) for k in ("scene_id", "image_date", "action", "reason", "reason_ko", "generated_at_before")} for i in need] if detail else [],
        )
        if need:
            problems.append(f"장면 폴더의 level_forecast.json {len(need)}개가 지금 자료와 맞지 않습니다(없거나 옛 자료로 만든 것).")
            actions.append("장면 전망 파일 다시 만들기: POST /scenes/level-forecast/refresh  본문 {\"region_id\": \"" + region_id + "\"} (갱신 도구가 마지막에 자동으로 부른다)")

    return {
        "region_id": region_id, "region_name": record.name, "origin": record.origin,
        "today_kst": today.isoformat(), "expected_latest": expected.isoformat(),
        "ok": not problems,
        "gauge": gauge, "weather": weather, "dam": dam, "scenes": scenes,
        "problems_ko": problems, "actions_ko": list(dict.fromkeys(actions)), "notes_ko": notes,
        "detail": detail,
    }


FEEDS_DESCRIPTION = (
    "전망이 최근 날짜에서 출발하려면 수위 자료가 어제까지 들어와 있어야 한다. 이 응답은 지역마다 ① 수위 자료 끝(`gauge.stations[].last_observed`·"
    "`behind_days`·`stale`) ② 기상 자료 끝과 제공자(`weather`, 합성이면 `synthetic=true`) ③ 댐 자료 ④ 시 자료 ⑤ 기준면 보정"
    "(`datum`: 적용한 단차·확인 결과·지금 WAMIS 영점표고가 얼마여야 하는지) ⑥ 다시 만들어야 하는 장면 전망 파일 수(`scenes.n_need_refresh`)를 "
    "주고, 문제가 있으면 `problems_ko`·`actions_ko` 에 무엇을 하면 되는지 적는다. `ok=true` 면 손댈 것이 없다"
    "(`notes_ko` 는 알아 둘 것 — 판정에 넣지 않는다). "
    "`expected_latest` 는 오늘(KST) 하루 전 — 일 자료가 나올 수 있는 가장 늦은 날이다."
)


@router.get(
    "/feeds",
    summary="Data freshness of every region — gauge / weather / dam / hourly / datum / scene forecast files",
    description=FEEDS_DESCRIPTION + " 모든 지역을 가벼운 판으로 준다(`detail=true` 면 지역마다 학습 산출물까지 읽어 고른 모델·수준 이동 의심까지).",
)
async def feeds_all(request: Request, detail: Annotated[bool, Query()] = False, gauge_only: Annotated[bool, Query(description="수위 자료가 있는 지역만")] = False) -> dict[str, Any]:
    state = request.app.state

    def work() -> list[dict[str, Any]]:
        out = []
        for record in state.regions.list():
            if gauge_only and not record.gauge_available:
                continue
            try:
                out.append(region_feed_status(state, record.id, detail=detail))
            except Exception as exc:  # noqa: BLE001 — 한 지역이 깨져도 나머지는 보여 준다
                out.append({"region_id": record.id, "region_name": record.name, "ok": False, "problems_ko": [f"상태를 읽지 못했습니다: {exc}"], "actions_ko": []})
        return out

    regions = await run_in_threadpool(work)
    today = _today_kst()
    return {
        "today_kst": today.isoformat(), "expected_latest": (today - dt.timedelta(days=1)).isoformat(),
        "n_regions": len(regions), "n_ok": sum(1 for r in regions if r.get("ok")),
        "kma_key_configured": _kma_key_configured(),
        "regions": regions,
        "refresh_tool_ko": REFRESH_TOOL_KO + " — 수위·기상·댐·시 자료를 호스트에서 받아 올리고 장면 전망 파일까지 다시 만든다(매일 한 번 cron 권장).",
    }


@router.get(
    "/regions/{region_id}/feeds",
    summary="Data freshness of one region (full detail: selected models, weather users, suspect datum steps)",
    description=FEEDS_DESCRIPTION + " 한 지역은 기본이 자세한 판이다 — `gauge.stations[].selected_models`(예측일수별로 고른 모델, 기상을 쓰는 예측일수), "
    "`suspect_steps`(설정에 없는 수준 이동 의심), `weather.used_by`(기상을 쓰는 지점). 404: 모르는 지역.",
)
async def feeds_region(region_id: str, request: Request, detail: Annotated[bool, Query()] = True) -> dict[str, Any]:
    _region_or_404(request, region_id)
    return await run_in_threadpool(region_feed_status, request.app.state, region_id, detail=detail)


# ── 호스트에서 받은 자료 올리기: 기상 ────────────────────────────────────────────


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError("유한한 숫자여야 합니다(NaN·inf 불가)")
    return value


class WeatherDailyRow(BaseModel):
    date: dt.date
    precipitation_mm: float | None = Field(default=None, ge=0, le=2000, description="일 강수량 mm. 비우면 무강수(0)로 저장 — 기상청 무강수일 표기와 같다")
    avg_temperature_c: float | None = Field(default=None, ge=-60, le=60)
    min_temperature_c: float | None = Field(default=None, ge=-60, le=60)
    max_temperature_c: float | None = Field(default=None, ge=-60, le=60)
    humidity_pct: float | None = Field(default=None, ge=0, le=100)

    _check = field_validator("precipitation_mm", "avg_temperature_c", "min_temperature_c", "max_temperature_c", "humidity_pct")(_finite)


class WeatherDailyUpload(BaseModel):
    station_id: str = Field(pattern=r"^\d{1,4}$", description="기상청 ASOS 지점 번호 — 이 지역 기상 파일의 지점과 같아야 한다(대청 133 대전, 부산 159)")
    station_name: str | None = Field(default=None, max_length=40)
    source: str | None = Field(default=None, max_length=120, description="어디서 받았는지(기록용). 예: host:kma_asos")
    rows: list[WeatherDailyRow] = Field(min_length=1, max_length=20000)
    replace_station: bool = Field(default=False, description="기존 실측 파일과 지점이 달라도 교체한다(모델은 기존 지점 자료로 학습했으므로 재학습 전에는 쓰지 말 것)")


@router.post(
    "/regions/{region_id}/weather/daily",
    summary="Upload KMA ASOS daily observations fetched outside this server (same file and merge rule as the collect job)",
    description=(
        "이 서버가 기상청에 닿지 못할 때(바깥 연결 불가·`KMA_API_KEY` 없음) 호스트에서 받은 **기상청 ASOS 일 관측**을 올린다. "
        "지역 사본 `weather/asos_daily.json` 에 날짜 기준으로 병합(같은 날짜는 새 값)하고 매니페스트 `weather` 를 갱신한다 — 수집 잡"
        "(`POST …/weather/collect`)과 같은 파일·같은 규칙이므로 예측기가 바로 읽는다. 강수 빈칸은 무강수(0)로 저장한다. "
        "실측만 받는다(합성 샘플은 이 입구로 올릴 수 없다). 기존 파일이 실측이고 지점이 다르면 422 — 모델은 기존 지점 자료로 학습했다. "
        "기존 파일이 합성 샘플이면 교체하고 `warnings` 로 알린다. 422: 지점 불일치·미래 날짜·범위 밖 값. 404: 모르는 지역."
    ),
)
async def weather_daily_upload(region_id: str, payload: WeatherDailyUpload, request: Request) -> dict[str, Any]:
    _region_or_404(request, region_id)
    registry = _regions(request)
    today = _today_kst()
    future = sorted({r.date.isoformat() for r in payload.rows if r.date > today})
    if future:
        raise HTTPException(status_code=422, detail=f"미래 날짜의 관측은 올릴 수 없습니다(오늘 {today.isoformat()}): {', '.join(future[:5])}")

    def work() -> dict[str, Any]:
        _rows, meta = registry.weather_document(region_id)
        existing_provider = str(meta.get("provider") or "")
        existing_station = str(meta.get("station_id") or "")
        if existing_provider == PROVIDER_ASOS and existing_station and existing_station != payload.station_id and not payload.replace_station:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"이 지역의 기상 파일은 기상청 ASOS 지점 {existing_station}({meta.get('station_name') or '이름 없음'}) 자료이고 모델도 그 자료로 학습했습니다 — "
                    f"지점 {payload.station_id} 자료와 섞을 수 없습니다. station_id 를 {existing_station} 로 맞춰 올리세요"
                    "(정말 지점을 바꾸려면 replace_station=true, 그 뒤 재학습)."
                ),
            )
        rows = load_weather_script().normalise([r.model_dump(mode="json") for r in payload.rows])
        first, last = dt.date.fromisoformat(rows[0]["date"]), dt.date.fromisoformat(rows[-1]["date"])
        document, warnings, n_new = store_weather_rows(
            registry, region_id, rows,
            provider_name=PROVIDER_ASOS, source=payload.source or "upload", station_id=payload.station_id,
            station_name=payload.station_name, collected_range=(first, last),
            extra={"uploaded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
        )
        return {
            "region_id": region_id, "provider": PROVIDER_ASOS, "station_id": payload.station_id, "station_name": document.get("station_name"),
            "n_rows": len(rows), "n_new": n_new, "n_total": len(document["rows"]), "period": document["fetched_range"],
            "uploaded_range": [first.isoformat(), last.isoformat()],
            "missing_dates": document["missing_dates"][:60], "n_missing": len(document["missing_dates"]),
            "warnings": warnings,
            "next_ko": "전망은 다음 요청부터 이 자료를 읽는다. 장면 폴더의 level_forecast.json 은 POST /scenes/level-forecast/refresh 로 다시 만든다.",
        }

    return await run_in_threadpool(work)


# ── 호스트에서 받은 자료 올리기: 댐 ──────────────────────────────────────────────


class DamDailyRow(BaseModel):
    date: dt.date
    dam_level_m: float | None = None
    inflow_cms: float | None = None
    outflow_cms: float | None = None
    power_cms: float | None = None
    spillway_cms: float | None = None
    other_cms: float | None = None
    intake_cms: float | None = None
    rain_mm: float | None = None

    _check = field_validator(*DAM_FIELDS.values())(_finite)


class DamDailyUpload(BaseModel):
    dam_code: str = Field(pattern=r"^\d{7}$", description="WAMIS 댐 코드(7자리). 대청 3008110")
    dam_name: str | None = Field(default=None, max_length=80)
    source: str | None = Field(default=None, max_length=120)
    rows: list[DamDailyRow] = Field(min_length=1, max_length=20000)


@router.post(
    "/regions/{region_id}/dam/daily",
    summary="Upload dam operation daily rows fetched outside this server (same file and merge rule as the collect job)",
    description=(
        "호스트에서 받은 WAMIS 댐 일 운영 자료(저수위·유입·총방류 …)를 지역 사본 `weather/dam_daily.json` 에 날짜 기준으로 병합한다 — "
        "수집 잡(`POST …/dam/collect`)과 같은 파일. 기존 파일의 댐 코드와 다르면 422. 댐 자료는 예측기 `ridge_arx_season` 의 입력이며, "
        "지금 고른 모델에는 쓰이지 않는다(없어도 전망에 지장 없음). 404: 모르는 지역."
    ),
)
async def dam_daily_upload(region_id: str, payload: DamDailyUpload, request: Request) -> dict[str, Any]:
    _region_or_404(request, region_id)
    registry = _regions(request)

    def work() -> dict[str, Any]:
        _rows, meta = registry.load_dam_rows(region_id)
        existing_code = str(meta.get("dam_code") or "")
        if existing_code and existing_code != payload.dam_code:
            raise HTTPException(status_code=422, detail=f"이 지역의 댐 자료는 댐 코드 {existing_code} 입니다 — {payload.dam_code} 자료와 섞을 수 없습니다")
        by_date = {r.date.isoformat(): r for r in payload.rows}
        rows = [{"date": day, **{key: getattr(by_date[day], key) for key in DAM_FIELDS.values()}} for day in sorted(by_date)]
        doc, n_new = store_dam_rows(registry, region_id, rows, dam_code=payload.dam_code, dam_name=payload.dam_name, source=payload.source)
        return {"region_id": region_id, "dam_code": payload.dam_code, "dam_name": doc.get("dam_name"), "n_rows": len(rows), "n_new": n_new, "n_total": doc["n"], "period": doc["period"]}

    return await run_in_threadpool(work)


# ── 장면 전망 파일 다시 만들기 ───────────────────────────────────────────────────


class LevelForecastRefreshRequest(BaseModel):
    region_id: str | None = Field(default=None, max_length=64, description="이 지역의 장면만. 비우면 모든 지역")
    scene_ids: list[str] | None = Field(default=None, max_length=2000, description="이 장면들만. 비우면 (지역의) 모든 장면")
    mode: Literal["needed", "all"] = Field(default="needed", description="needed: 자료·모델이 바뀌어 내용이 달라질 장면만(없는 파일 포함). all: 전부")
    dry_run: bool = Field(default=False, description="true 면 대상만 알려 주고 쓰지 않는다")


@router.post(
    "/scenes/level-forecast/refresh",
    summary="Rebuild level_forecast.json of delivered scenes from the data on hand now (creates missing files)",
    description=(
        "장면 폴더의 `level_forecast.json` 은 납품 단계가 **그 시점의 자료로** 한 번 쓰고 끝난다. 수위·기상 자료를 갱신한 뒤 이 요청을 "
        "보내면 지금 자료로 다시 쓴다 — 촬영일이 자료 밖이라 자료 끝에서 출발했던 전망(`as_of_clamped=true`)이 촬영일에서 출발하게 되고, "
        "전망 구간의 관측 대조값(`observed_m`)이 채워진다. 이 기능 이전에 납품돼 파일이 없는 장면에는 새로 만든다. "
        "`mode=needed`(기본)는 내용이 달라질 장면만 고른다: 파일 없음·옛 규칙으로 쓴 파일·모델이나 기준면이 바뀜·전망 창이 다 차기 전에 "
        "자료가 늘어남. 전망 창(촬영일 + 30일)이 이미 다 관측된 옛 장면은 건너뛴다. `mode=all` 은 전부 다시 쓴다(장면당 약 1초). "
        "돌고 있는 파이프라인의 장면과 납품 단계까지 가지 못한 장면은 건드리지 않는다. 파일은 임시 파일로 쓴 뒤 바꿔치기하므로 "
        "읽는 쪽이 반쯤 쓰인 파일을 보지 않는다. 응답 `items[]` {scene_id, region_id, image_date, action(refreshed|created|fresh|skipped|failed|"
        "would_refresh|would_create), reason, reason_ko, n, n_ok, as_of[], as_of_clamped, station_errors}. 404: 모르는 지역."
    ),
)
async def level_forecast_refresh(request: Request, payload: LevelForecastRefreshRequest | None = None) -> dict[str, Any]:
    body = payload or LevelForecastRefreshRequest()
    jobs = getattr(request.app.state, "scene_pipeline", None)
    if jobs is None or not hasattr(jobs, "refresh_level_forecasts"):
        raise HTTPException(status_code=503, detail="장면 파이프라인이 설치되지 않은 서버입니다")
    if body.region_id is not None:
        _region_or_404(request, body.region_id)
    result = await run_in_threadpool(
        jobs.refresh_level_forecasts, region_id=body.region_id, scene_ids=body.scene_ids, mode=body.mode, dry_run=body.dry_run,
    )
    if body.scene_ids:
        known = {i["scene_id"] for i in result["items"]}
        result["unknown_scene_ids"] = [s for s in body.scene_ids if s not in known]
    return result


__all__ = [
    "DamDailyUpload",
    "LevelForecastRefreshRequest",
    "WeatherDailyUpload",
    "region_feed_status",
    "router",
]
