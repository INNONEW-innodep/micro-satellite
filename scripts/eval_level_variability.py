#!/usr/bin/env python3
"""지점별 수위 변동과 시계열 예측 오차의 관계 점검 — 읽기만 한다(학습·선택 없음).

묻는 것: 수위가 원래 잘 움직이지 않는 지점이라서 시계열 예측이 잘 맞는 것인가, 그런 지점은 어디인가.

- 변동: 내장 지역의 일 수위(`regions/<id>/gauge/series.json`)에서 수위 분포 폭과 1·7·30일 사이 변화 크기를 센다.
- 오차: 지점별 산출물(`regions/<id>/models/gauge/<지점>.json`)에 저장된 시험 연도 백테스트(정답·예측·직전값)를
  '조용한 날 / 움직인 날'로 갈라 본다. 모델을 다시 학습하거나 고르지 않으므로 저장된 선택과 수치는 그대로다.

용어
- 움직인 날: 원점에서 목표일까지 실제 수위가 문턱(`MOVE_THRESHOLD_M`)보다 크게 변한 날. 나머지가 조용한 날.
- 따라간 비율: 움직인 날에 (예측 − 원점 수위) ÷ (실제 − 원점 수위)의 중앙값. 1 이면 변화를 다 따라간 것, 0 이면 제자리.
- NSE: 1 − MSE ÷ 시험 연도 수위 분산. 0 이면 '그 해 평균만 말한 것'과 같은 점수다.

    python scripts/eval_level_variability.py --out <결과.json> [--markdown <표.md>] [--figure <그림.png>]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.gauge.regions import RegionRegistry
from backend.app.gauge.training import load_artifacts

SCHEMA = "watercast.gauge.check.level_variability/1"
DEFAULT_OUT = ROOT / "docs" / "presentation" / "data" / "level_variability.json"
CHANGE_DAYS: tuple[int, ...] = (1, 7, 30)
BACKTEST_HORIZONS: tuple[int, ...] = (1, 7, 30)
# 원점에서 목표일까지 이보다 크게 변하면 '움직인 날'(m). 하루는 5 cm, 한 주·한 달은 10 cm.
MOVE_THRESHOLD_M: dict[int, float] = {1: 0.05, 7: 0.10, 30: 0.10}
# 견줄 눈금으로만 쓴다: 위성 수위 오차(시립대 모델 2 신뢰 게이트, 부산 4곳·2020년 2~4월 갈수기, 표본 내).
SAT_LEVEL_ERROR_M = 0.0566
# 한 주에 10 cm 넘게 움직인 주의 비율로 나눈 세 묶음의 경계(이 점검에서 정한 값).
TIER_CUTS: tuple[float, float] = (0.25, 0.60)
TIERS: tuple[tuple[str, str], ...] = (("steady", "평소 고정"), ("eventful", "가끔 움직임"), ("always", "늘 움직임"))
# 위성 수위를 수위계와 견준 기간(지역별). 그 기간에 수위가 얼마나 움직였는지 따로 센다.
REFERENCE_WINDOWS: dict[str, tuple[str, str]] = {"nakdong_busan": ("2020-02-01", "2020-04-30")}
TERRAIN_KO = {
    "mainstem": "본류",
    "mainstem_tidal": "본류(감조)",
    "estuary": "하구",
    "tributary": "지류",
    "dam_downstream": "댐 하류",
    "reservoir": "저수지",
}
MIN_VALUES = 30


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def level_stats(y: np.ndarray) -> dict[str, Any]:
    """수위 분포 폭 — 홍수 며칠에 끌려가지 않도록 분위수 폭을 함께 낸다."""

    v = _finite(np.asarray(y, dtype=float))
    out: dict[str, Any] = {"n_days": int(v.size)}
    if v.size < MIN_VALUES:
        return out
    q = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    out.update(
        median_m=float(q[3]),
        std_m=float(v.std()),
        iqr_m=float(q[4] - q[2]),
        p05_95_m=float(q[5] - q[1]),
        p01_99_m=float(q[6] - q[0]),
        min_max_m=float(v.max() - v.min()),
    )
    return out


def change_stats(y: np.ndarray, days: int, threshold_m: float) -> dict[str, Any]:
    """``days`` 일 사이 수위 변화의 크기(양 끝이 모두 관측된 쌍만)."""

    y = np.asarray(y, dtype=float)
    if y.size <= days:
        return {"n": 0}
    a = np.abs(_finite(y[days:] - y[:-days]))
    out: dict[str, Any] = {"n": int(a.size), "threshold_m": threshold_m}
    if a.size < MIN_VALUES:
        return out
    moving = a > threshold_m
    sq = a**2
    top = max(1, round(a.size * 0.05))
    out.update(
        median_abs_m=float(np.median(a)),
        p90_abs_m=float(np.percentile(a, 90)),
        p99_abs_m=float(np.percentile(a, 99)),
        max_abs_m=float(a.max()),
        rms_m=float(np.sqrt(sq.mean())),
        share_moving=float(moving.mean()),
        moving_median_abs_m=float(np.median(a[moving])) if moving.any() else None,
        share_within_sat_error=float((a <= SAT_LEVEL_ERROR_M).mean()),
        # 변화 제곱합 가운데 가장 크게 변한 5 % 가 차지하는 몫 — 오차가 며칠에 몰리는 정도
        top5pct_share_of_squares=float(np.sort(sq)[-top:].sum() / sq.sum()) if sq.sum() > 0 else None,
    )
    return out


def tier_of(share_week_moving: float) -> str:
    if share_week_moving < TIER_CUTS[0]:
        return "steady"
    if share_week_moving < TIER_CUTS[1]:
        return "eventful"
    return "always"


def _part(error: np.ndarray, change: np.ndarray, step: np.ndarray, mask: np.ndarray, total_sq: float) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    e = error[mask]
    out: dict[str, Any] = {
        "n": n,
        "mae_m": float(np.abs(e).mean()),
        "rmse_m": float(np.sqrt((e**2).mean())),
        "bias_m": float(e.mean()),
        "median_move_m": float(np.median(np.abs(change[mask]))),
        "share_of_squared_error": float((e**2).sum() / total_sq) if total_sq > 0 else None,
    }
    moved = mask & (change != 0)
    if moved.any():
        out["followed_fraction_median"] = float(np.median(step[moved] / change[moved]))
    return out


def split_backtest(
    truth: Sequence[float], pred: Sequence[float], persistence: Sequence[float], threshold_m: float
) -> dict[str, Any]:
    """저장된 백테스트 한 줄을 조용한 날 / 움직인 날(오름·내림)로 가른다."""

    t = np.asarray(truth, dtype=float)
    p = np.asarray(pred, dtype=float)
    q = np.asarray(persistence, dtype=float)
    ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(q)
    t, p, q = t[ok], p[ok], q[ok]
    out: dict[str, Any] = {"n": int(t.size), "threshold_m": threshold_m}
    if t.size < MIN_VALUES:
        return out
    change = t - q  # 원점에서 목표일까지 실제로 변한 양
    step = p - q  # 예측이 원점에서 움직인 양
    error = p - t
    mse = float((error**2).mean())
    mse_persistence = float((change**2).mean())
    variance = float(t.var())
    total_sq = float((error**2).sum())
    calm = np.abs(change) <= threshold_m
    out.update(
        mae_m=float(np.abs(error).mean()),
        rmse_m=float(np.sqrt(mse)),
        persistence_rmse_m=float(np.sqrt(mse_persistence)),
        skill_vs_persistence=float(1 - mse / mse_persistence) if mse_persistence > 0 else None,
        nse=float(1 - mse / variance) if variance > 0 else None,
        nse_persistence=float(1 - mse_persistence / variance) if variance > 0 else None,
        truth_std_m=float(np.sqrt(variance)),
        share_calm=float(calm.mean()),
        share_error_within_sat_error=float((np.abs(error) <= SAT_LEVEL_ERROR_M).mean()),
        calm=_part(error, change, step, calm, total_sq),
        moving=_part(error, change, step, ~calm, total_sq),
        rising=_part(error, change, step, change > threshold_m, total_sq),
        falling=_part(error, change, step, change < -threshold_m, total_sq),
    )
    return out


def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float | None:
    """순위 상관(스피어만). 동률은 평균 순위."""

    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return None

    def ranks(v: np.ndarray) -> np.ndarray:
        order = v.argsort(kind="mergesort")
        r = np.empty(v.size, dtype=float)
        r[order] = np.arange(v.size, dtype=float)
        for value in np.unique(v):
            same = v == value
            if same.sum() > 1:
                r[same] = r[same].mean()
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def station_row(
    region_id: str, station: Any, series: Any, artifact: Mapping[str, Any], region_name: str | None = None
) -> dict[str, Any]:
    y = np.asarray(series.y, dtype=float)
    dates = np.asarray(series.dates).astype("datetime64[D]")
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    split = dict(artifact.get("split") or {})
    test_start = np.datetime64(split.get("test_start", "9999-12-31"))
    before_test = np.where(dates < test_start, y, np.nan)
    week_by_year: dict[str, float] = {}
    width_by_year: dict[str, float] = {}
    for year in sorted(set(years.tolist())):
        in_year = np.where(years == year, y, np.nan)
        c = change_stats(in_year, 7, MOVE_THRESHOLD_M[7])
        if c.get("n", 0) >= 200:
            week_by_year[str(year)] = c["share_moving"]
        lv = level_stats(in_year)
        if lv["n_days"] >= 200:
            width_by_year[str(year)] = lv["p05_95_m"]
    test_year = int(str(test_start)[:4])
    changes = {str(k): change_stats(y, k, MOVE_THRESHOLD_M[k]) for k in CHANGE_DAYS}
    backtests: dict[str, Any] = {}
    for h in BACKTEST_HORIZONS:
        stored = (artifact.get("backtest") or {}).get(str(h))
        cell = (artifact.get("horizons") or {}).get(str(h)) or {}
        if not stored:
            continue
        b = split_backtest(stored["truth"], stored["pred"], stored["persistence"], MOVE_THRESHOLD_M[h])
        b["forecaster_id"] = cell.get("forecaster_id")
        b["stored_test_rmse_m"] = (cell.get("test") or {}).get("rmse")
        backtests[str(h)] = b
    reference_window = None
    if region_id in REFERENCE_WINDOWS:
        start, end = REFERENCE_WINDOWS[region_id]
        inside = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
        reference_window = {"start": start, "end": end, **level_stats(np.where(inside, y, np.nan))}
    return {
        "region_id": region_id,
        "region_name": region_name or region_id,
        "station_id": station.id,
        "name": station.name,
        "terrain": getattr(station, "terrain", None),
        "period": [str(dates[0]), str(dates[-1])],
        "split": split,
        "level": level_stats(y),
        "change": changes,
        "level_before_test": level_stats(before_test),
        # 기준면이 바뀌었거나 수위를 낮춰 운영한 해가 끼면 전 기간 폭이 부풀므로, 한 해 안의 폭을 따로 낸다.
        "level_p05_95_by_year": width_by_year,
        "level_p05_95_year_median_m": _median(list(width_by_year.values())),
        "level_p05_95_year_median_before_test_m": _median([v for k, v in width_by_year.items() if int(k) < test_year]),
        "change_before_test": {str(k): change_stats(before_test, k, MOVE_THRESHOLD_M[k]) for k in CHANGE_DAYS},
        "share_week_moving_by_year": week_by_year,
        "tier": tier_of(changes["7"]["share_moving"]) if "share_moving" in changes["7"] else None,
        "reference_window": reference_window,
        "backtest": backtests,
    }


def _median(values: Sequence[float | None]) -> float | None:
    v = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    drivers = {
        "level_p05_95": lambda r: r["level_before_test"].get("p05_95_m"),
        "level_p05_95_year_median": lambda r: r.get("level_p05_95_year_median_before_test_m"),
        "level_std": lambda r: r["level_before_test"].get("std_m"),
        "day_change_rms": lambda r: r["change_before_test"]["1"].get("rms_m"),
        "week_change_median": lambda r: r["change_before_test"]["7"].get("median_abs_m"),
        "week_change_p90": lambda r: r["change_before_test"]["7"].get("p90_abs_m"),
        "week_share_moving": lambda r: r["change_before_test"]["7"].get("share_moving"),
    }
    correlations: dict[str, Any] = {}
    for name, pick in drivers.items():
        x = [pick(r) if pick(r) is not None else np.nan for r in rows]
        correlations[name] = {}
        for h in BACKTEST_HORIZONS:
            cells = [r["backtest"].get(str(h), {}) for r in rows]
            correlations[name][str(h)] = {
                key: rank_correlation(x, [c.get(key, np.nan) if c.get(key) is not None else np.nan for c in cells])
                for key in ("mae_m", "rmse_m", "skill_vs_persistence", "nse")
            }
    tiers: dict[str, Any] = {}
    for tier, label in TIERS:
        members = [r for r in rows if r["tier"] == tier]
        entry: dict[str, Any] = {"label_ko": label, "n": len(members), "stations": [r["station_id"] for r in members]}
        for h in BACKTEST_HORIZONS:
            cells = [r["backtest"].get(str(h), {}) for r in members]
            entry[str(h)] = {
                "mae_m": _median([c.get("mae_m") for c in cells]),
                "mae_calm_m": _median([c.get("calm", {}).get("mae_m") for c in cells]),
                "mae_moving_m": _median([c.get("moving", {}).get("mae_m") for c in cells]),
                "share_calm": _median([c.get("share_calm") for c in cells]),
                "nse": _median([c.get("nse") for c in cells]),
                "skill_vs_persistence": _median([c.get("skill_vs_persistence") for c in cells]),
            }
        tiers[tier] = entry
    overall: dict[str, Any] = {}
    for h in BACKTEST_HORIZONS:
        cells = [r["backtest"].get(str(h), {}) for r in rows]
        overall[str(h)] = {
            "share_calm": _median([c.get("share_calm") for c in cells]),
            "mae_calm_m": _median([c.get("calm", {}).get("mae_m") for c in cells]),
            "mae_moving_m": _median([c.get("moving", {}).get("mae_m") for c in cells]),
            "moving_share_of_squared_error": _median([c.get("moving", {}).get("share_of_squared_error") for c in cells]),
            "followed_rising": _median([c.get("rising", {}).get("followed_fraction_median") for c in cells]),
            "followed_falling": _median([c.get("falling", {}).get("followed_fraction_median") for c in cells]),
            "n_nse_at_most_0_1": int(sum(1 for c in cells if c.get("nse") is not None and c["nse"] <= 0.1)),
        }
    return {"rank_correlation_before_test_vs_test": correlations, "tiers": tiers, "overall_median": overall}


def build(regions_dir: Path, region_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """내장 지역만 읽는다(사용자 사본은 보지 않는다 — 저장된 산출물과 같은 자료여야 한다)."""

    registry = RegionRegistry(Path(regions_dir), Path(tempfile.mkdtemp(prefix="level_variability_empty_user_")))
    ids = list(region_ids or sorted(p.name for p in Path(regions_dir).iterdir() if (p / "region.json").is_file()))
    rows: list[dict[str, Any]] = []
    for region_id in ids:
        record = registry.get(region_id)
        series_set = registry.load_series(region_id)
        artifacts = load_artifacts(record.artifacts_dir)
        for station in series_set.stations:
            if station.id in artifacts:
                series = series_set.series[station.id]
                rows.append(station_row(region_id, station, series, artifacts[station.id], record.name))
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "move_threshold_m": {str(k): v for k, v in MOVE_THRESHOLD_M.items()},
        "sat_level_error_m": SAT_LEVEL_ERROR_M,
        "tier_cuts_share_week_moving": list(TIER_CUTS),
        "n_stations": len(rows),
        "stations": rows,
        "summary": summarize(rows),
        "notes_ko": [
            "변동은 내장 일 수위 전 기간, 오차는 산출물에 저장된 시험 연도 백테스트다. 모델을 다시 학습하거나 고르지 않았다.",
            "순위 상관의 변동 지표는 시험 연도 앞 자료로만 셌다(앞 자료의 변동으로 다음 해 오차를 짐작할 수 있는지).",
            "위성 수위 오차 0.0566 m 는 견줄 눈금일 뿐이다(부산 4곳·2020년 2~4월 갈수기, 표본 내).",
        ],
    }


def _cm(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value * 100:.{digits}f}"


def _pct(value: float | None, digits: int = 0) -> str:
    return "–" if value is None else f"{value * 100:.{digits}f}"


def _num(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:+.{digits}f}"


def _width(value_m: float | None) -> str:
    if value_m is None:
        return "–"
    return f"{value_m:.1f} m" if value_m >= 1.0 else f"{value_m * 100:.0f} cm"


def _region_short(row: Mapping[str, Any]) -> str:
    return str(row.get("region_name") or row["region_id"]).split(" (")[0]


def _sorted(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return sorted(payload["stations"], key=lambda r: r["change"]["7"].get("share_moving", 0.0))


def render_markdown(payload: Mapping[str, Any]) -> dict[str, str]:
    """문서에 넣는 표들. 열쇠 = 표 이름."""

    rows = _sorted(payload)
    tier_ko = dict(TIERS)
    tables: dict[str, str] = {}

    lines = [
        "| 지점 | 지역 | 지형 | 한 해 수위 폭(5~95 %, 연도 중앙값) | 전 기간 수위 폭(5~95 %) | 하루 변화 중앙값 (cm) | 한 주 변화 중앙값 (cm) | 한 주 10 cm 넘게 움직인 비율 (%) | 해마다 (최소~최대, %) | 움직인 주의 변화 중앙값 (cm) | 한 주 변화가 5.66 cm 안인 비율 (%) | 묶음 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        week = r["change"]["7"]
        by_year = list(r["share_week_moving_by_year"].values())
        span = f"{_pct(min(by_year))}~{_pct(max(by_year))}" if by_year else "–"
        lines.append(
            f"| {r['station_id']} | {_region_short(r)} | {TERRAIN_KO.get(r['terrain'], r['terrain'])} "
            f"| {_width(r.get('level_p05_95_year_median_m'))} | {_width(r['level'].get('p05_95_m'))} "
            f"| {_cm(r['change']['1'].get('median_abs_m'))} | {_cm(week.get('median_abs_m'))} | {_pct(week.get('share_moving'), 1)} "
            f"| {span} | {_cm(week.get('moving_median_abs_m'), 0)} | {_pct(week.get('share_within_sat_error'))} | {tier_ko.get(r['tier'], '–')} |"
        )
    tables["distribution"] = "\n".join(lines)

    for h in BACKTEST_HORIZONS:
        lines = [
            "| 지점 | 조용한 날 비율 (%) | 오차 전체 MAE (cm) | 조용한 날 MAE (cm) | 움직인 날 MAE (cm) | 움직인 날의 오차 몫 (%) | 오를 때 따라간 비율 (%) | 내릴 때 따라간 비율 (%) | NSE | 직전값 대비 개선율 (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            b = r["backtest"].get(str(h))
            if not b or "mae_m" not in b:
                continue
            lines.append(
                f"| {r['station_id']} | {_pct(b['share_calm'])} | {_cm(b['mae_m'])} | {_cm(b['calm'].get('mae_m'))} | {_cm(b['moving'].get('mae_m'))} "
                f"| {_pct(b['moving'].get('share_of_squared_error'))} | {_pct(b['rising'].get('followed_fraction_median'))} "
                f"| {_pct(b['falling'].get('followed_fraction_median'))} | {_num(b['nse'])} | {_pct(b['skill_vs_persistence'], 1)} |"
            )
        tables[f"backtest_{h}"] = "\n".join(lines)

    summary = payload["summary"]
    names = {
        "level_p05_95": "전 기간 수위 폭(5~95 %)",
        "level_p05_95_year_median": "한 해 수위 폭(5~95 %, 연도 중앙값)",
        "level_std": "수위 표준편차",
        "day_change_rms": "하루 변화 크기(제곱평균)",
        "week_change_median": "한 주 변화 중앙값",
        "week_change_p90": "한 주 변화 상위 10 % 값",
        "week_share_moving": "한 주 10 cm 넘게 움직인 비율",
    }
    lines = [
        "| 시험 연도 앞 자료의 변동 지표 | D+1 MAE | D+7 MAE | D+30 MAE | D+7 RMSE | D+7 개선율 | D+7 NSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in names.items():
        c = summary["rank_correlation_before_test_vs_test"][key]
        lines.append(
            f"| {label} | {_num(c['1']['mae_m'])} | {_num(c['7']['mae_m'])} | {_num(c['30']['mae_m'])} | {_num(c['7']['rmse_m'])} "
            f"| {_num(c['7']['skill_vs_persistence'])} | {_num(c['7']['nse'])} |"
        )
    tables["correlation"] = "\n".join(lines)

    lines = [
        "| 묶음 | 지점 수 | D+7 조용한 주 비율 (%) | D+7 MAE (cm) | 조용한 주 MAE (cm) | 움직인 주 MAE (cm) | D+7 NSE | D+7 개선율 (%) | D+30 MAE (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier, label in TIERS:
        t = summary["tiers"][tier]
        w = t["7"]
        lines.append(
            f"| {label} | {t['n']} | {_pct(w['share_calm'])} | {_cm(w['mae_m'])} | {_cm(w['mae_calm_m'])} | {_cm(w['mae_moving_m'])} "
            f"| {_num(w['nse'])} | {_pct(w['skill_vs_persistence'], 1)} | {_cm(t['30']['mae_m'])} |"
        )
    tables["tiers"] = "\n".join(lines)

    lines = [
        "| 지점 | 기간 | 관측일 | 수위 표준편차 (cm) | 수위 폭 5~95 % (cm) | 최소~최대 폭 (cm) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        w = r.get("reference_window")
        if not w or "std_m" not in w:
            continue
        lines.append(
            f"| {r['station_id']} | {w['start']} ~ {w['end']} | {w['n_days']} | {_cm(w['std_m'])} | {_cm(w['p05_95_m'])} | {_cm(w['min_max_m'])} |"
        )
    if len(lines) > 2:
        tables["reference_window"] = "\n".join(lines)
    return tables


def render_figure(payload: Mapping[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    for name in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK SC", "Malgun Gothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

    rows = list(reversed(_sorted(payload)))
    labels = [f"{r['station_id']} ({TERRAIN_KO.get(r['terrain'], r['terrain'])})" for r in rows]
    colors = {"steady": "#4c78a8", "eventful": "#f2a541", "always": "#d1495b"}
    pos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 9), sharey=True)

    ax = axes[0]
    ax.barh(pos, [r["change"]["7"]["share_moving"] * 100 for r in rows], color=[colors[r["tier"]] for r in rows])
    for cut in TIER_CUTS:
        ax.axvline(cut * 100, color="#555555", lw=0.8, ls="--")
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("한 주 사이 10 cm 넘게 움직인 비율 (%)")
    ax.set_title("얼마나 자주 움직이나", fontsize=11)

    ax = axes[1]
    ax.barh(pos, [r["level_p05_95_year_median_m"] for r in rows], color=[colors[r["tier"]] for r in rows])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("한 해 수위 폭, 5~95 % (연도 중앙값, m, 로그 눈금)")
    ax.set_title("한 해 안에서 얼마나 넓게 움직이나", fontsize=11)

    ax = axes[2]
    calm = [r["backtest"]["7"]["calm"].get("mae_m", np.nan) * 100 for r in rows]
    moving = [r["backtest"]["7"]["moving"].get("mae_m", np.nan) * 100 for r in rows]
    ax.hlines(pos, calm, moving, color="#bbbbbb", lw=1.2, zorder=1)
    ax.scatter(calm, pos, color="#4c78a8", s=28, zorder=2, label="조용한 주")
    ax.scatter(moving, pos, color="#d1495b", s=28, zorder=2, label="움직인 주(10 cm 넘게)")
    ax.axvline(SAT_LEVEL_ERROR_M * 100, color="#555555", lw=0.9, ls=":", label="위성 수위 오차(RMSE) 5.66 cm\n(부산 갈수기, 표본 내)")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("D+7 예측 오차 MAE (cm, 로그 눈금)")
    ax.set_title("7일 앞 예측 오차(시험 연도)", fontsize=11)
    ax.legend(loc="lower left", fontsize=8.5)

    for ax in axes:
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("지점별 수위 변동과 7일 앞 예측 오차 — 파랑 평소 고정 · 주황 가끔 움직임 · 빨강 늘 움직임", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="지점별 수위 변동과 시계열 예측 오차의 관계 점검")
    parser.add_argument("--regions-dir", type=Path, default=ROOT / "regions")
    parser.add_argument("--region", action="append", help="특정 지역만(여러 번 가능)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, help="문서용 표를 이 파일에 쓴다")
    parser.add_argument("--figure", type=Path, help="그림(PNG)을 이 파일에 쓴다")
    args = parser.parse_args(argv)

    payload = build(args.regions_dir, args.region)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"지점 {payload['n_stations']}곳 → {args.out}")
    if args.markdown:
        tables = render_markdown(payload)
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text("\n\n".join(f"<!-- {name} -->\n{body}" for name, body in tables.items()) + "\n", encoding="utf-8")
        print(f"표 {len(tables)}개 → {args.markdown}")
    if args.figure:
        render_figure(payload, args.figure)
        print(f"그림 → {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
