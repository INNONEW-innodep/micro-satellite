"""수위표 기준면(영점표고) 변경 보정 — 발표값을 모델이 학습한 기준으로 되돌린다 (2026-12-04).

배경: 환경부 수위관측소는 '수위표 읽음값'을 발표한다(해발 수위 EL.m = 읽음값 + 영점표고). 관측소 영점표고가
바뀌면 발표값이 하루아침에 몇 m 씩 옮겨 간다. 실제로 WAMIS 는 2026-01-01 부터 구포대교(+10.41 m)·삼랑진교
(+13.80 m)·금강교(+2.02 m)·읍내리(약 +0.98 m)를 새 기준으로 내보낸다. 모델은 그 이전 기준(2015~2024)으로
학습됐으므로 새 값을 그대로 이어 붙이면 전망이 수 m 어긋난다.

원칙
- **저장 파일은 발표값 그대로 둔다**(원자료 보존). 보정은 읽을 때 한다 — 일 자료는 ``RegionRegistry.load_series`` 가
  품질검사(QC) 앞에서, 시 자료는 시 단위 전망기에 넣기 직전에.
- 보정 뒤 값은 **모델 기준(변경 전 기준)** 이다. 예측·학습·평가·이력 응답이 모두 이 기준으로 한 줄에 놓인다.
  응답의 ``level_reference`` 가 EL.m 환산값과 현재 발표값과의 차를 알려 준다.
- 설정은 지역 자산 ``gauge/datum.json`` (schema ``watercast.gauge.datum/1``) — 사용자 사본에 같은 파일을 두면 그것이 우선,
  없으면 내장 파일. ``region.json`` 에 넣지 않은 이유: 사용자 사본의 매니페스트가 내장 것을 통째로 가려서, 앱 묶음만
  교체하는 갱신(update_app.sh)으로는 새 설정이 닿지 않기 때문이다.
- 이미 보정된 자료를 올린 경우 두 번 빼지 않도록, 변경 시각 앞뒤 며칠의 중앙값 차가 설정값의 절반에 못 미치면
  '단차 없음'으로 보고 적용하지 않는다(``check: "absent"``).

일 평균이 두 기준에 걸치는 날: WAMIS 일 수위는 그날 01시~다음날 00시(시 자료 HH=1..24) 24개의 평균이다.
변경 시각이 2026-01-01T00:00 이면 2025-12-31 일값에는 새 기준 값이 1/24 섞인다(구포대교 2.8188 = 2.3850 + 10.41/24).
그래서 날짜별 보정량 = offset × (그날 24개 시각 중 변경 시각 이후인 개수)/24 로 준다.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DATUM_SCHEMA = "watercast.gauge.datum/1"
DATUM_FILE = "gauge/datum.json"

GUARD_WINDOW_DAYS = 7      # 변경 시각 앞뒤로 비교할 유효 일수(최대)
GUARD_MAX_GAP_DAYS = 30    # 비교 창이 변경 시각에서 이보다 멀면 판정하지 않는다
GUARD_MIN_DAYS = 3         # 창마다 최소 유효 일수
GUARD_RATIO = 0.5          # 관측 단차 / 설정 단차 가 이보다 커야 '단차 있음'


@dataclass(frozen=True, slots=True)
class DatumShift:
    """발표값이 ``effective_from`` 이후 ``offset_m`` 만큼 옮겨 갔다(발표값 − 모델 기준값)."""

    effective_from: datetime
    offset_m: float
    basis_ko: str = ""
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_from": self.effective_from.isoformat(timespec="minutes"),
            "offset_m": self.offset_m,
            "estimated": self.estimated,
            "basis_ko": self.basis_ko,
        }


@dataclass(frozen=True, slots=True)
class StationDatum:
    station_id: str
    source_code: str = ""
    reference: dict[str, Any] = field(default_factory=dict)
    shifts: tuple[DatumShift, ...] = ()


def parse_effective(value: Any) -> datetime:
    """``YYYY-MM-DD`` · ``YYYY-MM-DDTHH:MM`` · ``YYYYMMDDHH``(WAMIS, HH 1..24) → 관측 시각."""

    text = str(value or "").strip()
    if len(text) == 10 and text.isdigit():
        return datetime(int(text[:4]), int(text[4:6]), int(text[6:8])) + timedelta(hours=int(text[8:10]))
    if len(text) == 8 and text.isdigit():
        return datetime(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return datetime.fromisoformat(text.replace("Z", "")).replace(tzinfo=None)


def _parse_day(value: Any) -> Date | None:
    text = str(value or "").strip()[:10]
    try:
        if len(text) == 8 and text.isdigit():
            return Date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        return Date.fromisoformat(text)
    except ValueError:
        return None


def parse_datum_document(payload: Any) -> dict[str, StationDatum]:
    """``gauge/datum.json`` 내용 → {지점 id: StationDatum}. 잘못된 항목은 건너뛴다(예측을 막지 않는다)."""

    if not isinstance(payload, Mapping):
        return {}
    stations = payload.get("stations")
    if not isinstance(stations, Mapping):
        return {}
    out: dict[str, StationDatum] = {}
    for station_id, item in stations.items():
        if not isinstance(item, Mapping):
            continue
        shifts: list[DatumShift] = []
        for raw in item.get("shifts") or []:
            if not isinstance(raw, Mapping):
                continue
            try:
                effective = parse_effective(raw.get("effective_from"))
                offset = float(raw.get("offset_m"))
            except (TypeError, ValueError):
                continue
            if offset != offset or offset == 0.0:
                continue
            shifts.append(DatumShift(effective, offset, str(raw.get("basis_ko") or ""), bool(raw.get("estimated"))))
        shifts.sort(key=lambda s: s.effective_from)
        reference = item.get("reference")
        out[str(station_id)] = StationDatum(
            station_id=str(station_id),
            source_code=str(item.get("source_code") or ""),
            reference=dict(reference) if isinstance(reference, Mapping) else {},
            shifts=tuple(shifts),
        )
    return out


def load_datum(path: Path | str) -> dict[str, StationDatum]:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        return parse_datum_document(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def find_station_datum(table: Mapping[str, StationDatum], station_id: str, source_code: str = "") -> StationDatum | None:
    """지점 id 로 찾고, 없으면 원천 관측소 코드(WAMIS)로 찾는다."""

    hit = table.get(str(station_id))
    if hit is not None:
        return hit
    code = str(source_code or "").strip()
    if code:
        for item in table.values():
            if item.source_code and item.source_code == code:
                return item
    return None


# ── 보정량 ─────────────────────────────────────────────────────────────────────────


def daily_fraction(effective_from: datetime, day: Date) -> float:
    """그날 일 평균을 이루는 24개 시각(D 01시 … D+1 00시) 가운데 변경 시각 이후인 비율."""

    first = datetime(day.year, day.month, day.day) + timedelta(hours=1)
    last = first + timedelta(hours=23)
    if effective_from <= first:
        return 1.0
    if effective_from > last:
        return 0.0
    hours_before = int((effective_from - first).total_seconds() // 3600)
    if first + timedelta(hours=hours_before) < effective_from:
        hours_before += 1  # 정시가 아니면 다음 정시부터 새 기준
    return max(0.0, min(1.0, (24 - hours_before) / 24.0))


def daily_offset(shifts: Sequence[DatumShift], day: Date) -> float:
    return sum(s.offset_m * daily_fraction(s.effective_from, day) for s in shifts)


def hourly_offset(shifts: Sequence[DatumShift], stamp: datetime) -> float:
    return sum(s.offset_m for s in shifts if stamp >= s.effective_from)


def _judge(before: Sequence[float], after: Sequence[float], offset: float) -> tuple[str, float | None]:
    """앞뒤 창의 중앙값 차로 단차가 자료에 실제로 있는지 본다 → (check, observed_step_m)."""

    if len(before) < GUARD_MIN_DAYS or len(after) < GUARD_MIN_DAYS:
        return "unverified", None
    observed = statistics.median(after) - statistics.median(before)
    ratio = observed / offset if offset else 0.0
    return ("confirmed" if ratio > GUARD_RATIO else "absent"), round(observed, 4)


def _windows(points: Sequence[tuple[datetime, float]], shift: DatumShift, *, per_day: int) -> tuple[list[float], list[float]]:
    """변경 시각 앞뒤로 가까운 값들(시각순 points). 두 기준이 섞인 날은 호출 쪽에서 미리 뺀다."""

    limit = timedelta(days=GUARD_MAX_GAP_DAYS)
    size = GUARD_WINDOW_DAYS * per_day
    before = [v for t, v in points if t < shift.effective_from and shift.effective_from - t <= limit][-size:]
    after = [v for t, v in points if t >= shift.effective_from and t - shift.effective_from <= limit][:size]
    return before, after


def _summary(station: StationDatum, results: list[dict[str, Any]], latest_offset: float, n_corrected: int, unit_ko: str) -> dict[str, Any]:
    applied = [r for r in results if r["applied"]]
    if applied:
        note = (
            f"발표값이 바뀐 기준(영점표고)으로 들어온 구간 {n_corrected}{unit_ko}을 변경 전 기준으로 되돌렸습니다. "
            "이 지점의 수위·전망은 모두 변경 전 기준(모델이 학습한 기준)입니다."
        )
    elif any(r["check"] == "absent" for r in results):
        note = "설정된 기준면 변경이 자료에서 보이지 않아(이미 보정된 값으로 판단) 보정하지 않았습니다."
    else:
        note = "기준면 변경 구간의 자료가 없어 보정한 값이 없습니다."
    return {
        "schema": DATUM_SCHEMA,
        "source_code": station.source_code or None,
        "reference": dict(station.reference),
        "shifts": results,
        "n_corrected": n_corrected,
        "applied_offset_latest_m": round(latest_offset, 4),
        "note_ko": note if station.shifts else "기준면 변경 이력이 없습니다.",
    }


def correct_daily_rows(rows: Sequence[Mapping[str, Any]], station: StationDatum | None) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """일 수위 행(``date``, ``water_level_m``)을 모델 기준으로 되돌린다 → (행, 보정 기록). 설정이 없으면 (행 그대로, None)."""

    if station is None:
        return [dict(r) for r in rows], None
    parsed: list[tuple[int, Date, float]] = []
    for index, row in enumerate(rows):
        day = _parse_day(row.get("date"))
        try:
            value = float(row.get("water_level_m"))
        except (TypeError, ValueError):
            continue
        if day is None or value != value:
            continue
        parsed.append((index, day, value))
    parsed.sort(key=lambda item: item[1])
    out = [dict(r) for r in rows]
    results: list[dict[str, Any]] = []
    active: list[DatumShift] = []
    for shift in station.shifts:
        fractions = [daily_fraction(shift.effective_from, d) for _, d, _ in parsed]
        eff_day = shift.effective_from.date()
        # 두 기준이 섞인 날(비율이 0 도 1 도 아닌 날)은 비교에서 뺀다
        before = [v for (_, d, v), f in zip(parsed, fractions) if f == 0.0 and (eff_day - d).days <= GUARD_MAX_GAP_DAYS][-GUARD_WINDOW_DAYS:]
        after = [v for (_, d, v), f in zip(parsed, fractions) if f == 1.0 and (d - eff_day).days <= GUARD_MAX_GAP_DAYS][:GUARD_WINDOW_DAYS]
        if not any(f > 0.0 for f in fractions):
            check, observed = "not_reached", None
        else:
            check, observed = _judge(before, after, shift.offset_m)
        applied = check in ("confirmed", "unverified")
        if applied:
            active.append(shift)
        results.append({**shift.to_dict(), "applied": applied, "check": check, "observed_step_m": observed})
    n_corrected = 0
    latest = 0.0
    first_corrected: str | None = None
    for index, day, value in parsed:
        offset = daily_offset(active, day)
        latest = offset
        if offset == 0.0:
            continue
        out[index]["water_level_m"] = round(value - offset, 4)
        n_corrected += 1
        if first_corrected is None:
            first_corrected = day.isoformat()
    info = _summary(station, results, latest, n_corrected, "일")
    info["first_corrected"] = first_corrected
    return out, info


def correct_hourly_rows(rows: Sequence[Sequence[Any]], station: StationDatum | None) -> tuple[list[list[Any]], dict[str, Any] | None]:
    """시 수위 행(``[YYYYMMDDHH, m]``)을 모델 기준으로 되돌린다 → (행, 보정 기록)."""

    if station is None:
        return [list(r) for r in rows], None
    parsed: list[tuple[int, datetime, float]] = []
    for index, row in enumerate(rows):
        try:
            stamp = parse_effective(row[0])
            value = float(row[1])
        except (TypeError, ValueError, IndexError):
            continue
        if value != value:
            continue
        parsed.append((index, stamp, value))
    parsed.sort(key=lambda item: item[1])
    out = [list(r) for r in rows]
    results: list[dict[str, Any]] = []
    active: list[DatumShift] = []
    points = [(t, v) for _, t, v in parsed]
    for shift in station.shifts:
        if not any(t >= shift.effective_from for t, _ in points):
            check, observed = "not_reached", None
        else:
            before, after = _windows(points, shift, per_day=24)
            if len(before) < GUARD_MIN_DAYS * 24 or len(after) < GUARD_MIN_DAYS * 24:
                check, observed = "unverified", None
            else:
                check, observed = _judge(before, after, shift.offset_m)
        applied = check in ("confirmed", "unverified")
        if applied:
            active.append(shift)
        results.append({**shift.to_dict(), "applied": applied, "check": check, "observed_step_m": observed})
    n_corrected = 0
    latest = 0.0
    for index, stamp, value in parsed:
        offset = hourly_offset(active, stamp)
        latest = offset
        if offset == 0.0:
            continue
        out[index][1] = round(value - offset, 3)
        n_corrected += 1
    return out, _summary(station, results, latest, n_corrected, "시간")


def level_reference(info: Mapping[str, Any] | None) -> dict[str, Any]:
    """응답에 싣는 '이 수위 값의 기준' — EL.m 환산과 현재 발표값과의 차.

    ``value`` 를 응답의 수위(모델 기준)라 할 때: EL.m = value + ``to_el_offset_m``,
    지금 WAMIS 가 내보내는 값 = value + ``published_offset_m``.
    """

    reference = dict((info or {}).get("reference") or {})
    kind = str(reference.get("kind") or "unknown")
    zero = reference.get("zero_elevation_el_m")
    # 지금 원천이 내보내는 값과의 차 = 지금까지 적용 시각이 지난 변경의 합(자료가 아직 그 날짜에 못 미쳤어도 같다)
    now_kst = (datetime.now(timezone.utc) + timedelta(hours=9)).replace(tzinfo=None)
    published = 0.0
    for shift in (info or {}).get("shifts") or []:
        try:
            if parse_effective(shift.get("effective_from")) <= now_kst:
                published += float(shift.get("offset_m") or 0.0)
        except (TypeError, ValueError):
            continue
    if kind == "elevation":
        to_el: float | None = 0.0
        note = "값이 곧 해발 수위(EL.m)입니다."
    elif kind == "staff_gauge" and isinstance(zero, (int, float)):
        to_el = float(zero)
        note = f"수위표 읽음값입니다. 해발 수위(EL.m) = 값 {to_el:+.3f} m."
    else:
        to_el = None
        note = "원천(WAMIS) 발표값 그대로입니다. 이 지점의 기준(영점표고) 정보는 등록돼 있지 않습니다."
    if published:
        note += f" 현재 발표값(변경 뒤 기준) = 값 {published:+.2f} m."
    extra = str(reference.get("note_ko") or "").strip()
    return {
        "kind": kind,
        "unit": "m",
        "zero_elevation_el_m": float(zero) if isinstance(zero, (int, float)) else None,
        "to_el_offset_m": to_el,
        "published_offset_m": round(published, 4),
        "applied_offset_latest_m": round(float((info or {}).get("applied_offset_latest_m") or 0.0), 4),
        "shifts": [dict(s) for s in (info or {}).get("shifts") or []],
        "note_ko": (note + (" " + extra if extra else "")).strip(),
    }


# ── 설정에 없는 단차 찾기(자료 상태 점검용) ─────────────────────────────────────────────


def suspect_steps(rows: Sequence[Mapping[str, Any]], *, since: str | None = None, min_step_m: float = 0.5, window: int = 30) -> list[dict[str, Any]]:
    """하루 사이에 생겨 ``window`` 일 넘게 유지되는 수준 이동(기준면 변경 의심)을 찾는다.

    홍수(며칠 뒤 되돌아옴)·댐 수위의 계절 변화(서서히 변함)가 걸리지 않게 네 가지를 모두 요구한다:
    ① 앞뒤 ``window`` 일 중앙값 차가 ``min_step_m`` 이상 ② 앞뒤 7일 중앙값 차도 같은 방향으로 그 60 % 이상
    ③ 이동이 하루(두 기준이 섞인 날 하나 허용) 안에 일어남 ④ 이동 앞 5일·뒤 5일이 각각 잔잔함(변동 폭이 이동의 30 % 이하).
    보(洑) 수문 조작처럼 실제 수위가 하루 만에 옮겨 가 유지되는 경우도 걸리므로 '의심' 신호일 뿐이고 자동으로 보정하지 않는다 —
    시 자료와 이웃 지점을 확인한 뒤 ``gauge/datum.json`` 에 적는다.
    """

    points: list[tuple[str, float]] = []
    for row in rows:
        day = _parse_day(row.get("date"))
        try:
            value = float(row.get("water_level_m"))
        except (TypeError, ValueError):
            continue
        if day is not None and value == value:
            points.append((day.isoformat(), value))
    points.sort()
    n = len(points)
    if n < 2 * window + 8:
        return []
    values = [v for _, v in points]
    found: list[dict[str, Any]] = []
    k = window + 1
    while k < n - 5:
        date = points[k][0]
        if since and date < since:
            k += 1
            continue
        jump = values[k] - values[k - 2]  # k-1 은 두 기준이 섞인 날일 수 있어 건너뛴다
        if abs(jump) < min_step_m:
            k += 1
            continue
        after_long = values[k : k + window]
        step_long = statistics.median(after_long) - statistics.median(values[k - 1 - window : k - 1])
        step_week = statistics.median(values[k : k + 7]) - statistics.median(values[k - 8 : k - 1])
        before, after = values[k - 6 : k - 1], values[k : k + 5]
        calm = max(0.3 * abs(step_long), 0.1)
        persistent = (
            abs(step_long) >= min_step_m
            and step_long * step_week > 0
            and abs(step_week) >= 0.6 * abs(step_long)
            and jump * step_long > 0
            and abs(jump) >= 0.6 * abs(step_long)
            and max(before) - min(before) <= calm
            and max(after) - min(after) <= calm
        )
        if persistent:
            found.append({
                "date": date, "step_m": round(step_long, 3), "one_day_jump_m": round(jump, 3), "days_after": len(after_long),
                # 관측소 영점표고는 보통 해가 바뀔 때 고친다 — 1월 1일 전후면 기준면 변경일 가능성이 높다
                "at_year_boundary": date[5:] in {"12-31", "01-01", "01-02", "01-03"},
            })
            k += window
        else:
            k += 1
    return found


__all__ = [
    "DATUM_FILE", "DATUM_SCHEMA", "DatumShift", "StationDatum", "correct_daily_rows", "correct_hourly_rows", "daily_fraction",
    "daily_offset", "find_station_datum", "hourly_offset", "level_reference", "load_datum", "parse_datum_document", "parse_effective",
    "suspect_steps",
]
