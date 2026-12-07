#!/usr/bin/env python3
"""수위계만 있는 지점을 **면적 전용 위성 위치**로 내장 지역 정의에 넣는다(2026-12-07).

WBMS ③ calc_wlwa 는 AOI·DEM 이 준비된 지점만 수위를 낸다. 수위계만 있는 지점(예: 대청댐 유역 금강1교)은
지점 둘레의 고정 구간(정사각형, EPSG:32652)을 `region.json` 의 `satellite.locations.<loc_id>` 에 ``area_only: true`` 로 적고,
이미 있는 탐지 마스크에서 구간 안 수체 화소를 세어 `satellite/levels.json` 에 **수위 없는 기록**으로 남긴다.
그러면 위성 위치 표·관측 지점 목록에 그 지점이 나오고 날짜별 수체 면적이 붙는다.

- 위성 수위는 만들지 않는다. `gauge.satellite_location_links`(수위 산출 연결)도 건드리지 않는다.
- 구간은 마스크 원해상도(3 m) 격자에 맞춰 잡는다. 마스크가 구간을 95 % 이상 덮지 않는 장면은 기록하지 않는다.
- 멱등: 같은 입력이면 파일이 바뀌지 않는다(다른 위치·다른 기록은 손대지 않는다).

    .venv/bin/python scripts/add_area_only_location.py --region geum_daecheong --loc-id geumgang1gyo \\
        --station 금강1교 --obscd 3008695 --lon 127.416667 --lat 36.454722 --river 금강 --size-m 600
    .venv/bin/python scripts/add_area_only_location.py … --dry-run     # 결과만 출력

돌고 있는 설치본의 사용자 장면(운영 중 올린 영상)은 이 스크립트가 아니라 API 가 채운다:
`POST /api/v1/regions/{region_id}/satellite/levels/area-fill`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGIONS_DIR = ROOT / "regions"
sys.path.insert(0, str(ROOT))

from backend.app.gauge.location_area import AREA_ONLY_PIXEL_M, scene_area_records  # noqa: E402

LEVELS_NOTE_KO = (
    " `area_only: true` 기록은 면적 전용 위치(수위계만 있는 지점 둘레 구간)의 수체 면적이다 — "
    "수위 값은 없고(null) 탐지 마스크에서 구간 안 수체 화소를 센 값이다."
)


def to_lonlat(xs: list[float], ys: list[float], crs: str = "EPSG:32652") -> list[list[float]]:
    from rasterio.warp import transform

    lons, lats = transform(crs, "EPSG:4326", xs, ys)
    return [[round(float(lon), 6), round(float(lat), 6)] for lon, lat in zip(lons, lats)]


def tile_bbox(lon: float, lat: float, size_m: float, crs: str = "EPSG:32652") -> list[float]:
    """지점 좌표를 가운데 둔 정사각형 — 왼쪽·아래 변을 마스크 격자(3 m)에 맞춘다."""

    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", crs, [lon], [lat])
    step = AREA_ONLY_PIXEL_M
    side = round(size_m / step) * step
    minx = round((xs[0] - side / 2) / step) * step
    miny = round((ys[0] - side / 2) / step) * step
    return [float(minx), float(miny), float(minx + side), float(miny + side)]


def build_location(args: argparse.Namespace, crs: str) -> dict[str, Any]:
    minx, miny, maxx, maxy = tile_bbox(args.lon, args.lat, args.size_m, crs)
    corners = to_lonlat([minx, maxx, maxx, minx], [maxy, maxy, miny, miny], crs)  # 왼쪽 위부터 시계 방향
    center = to_lonlat([(minx + maxx) / 2], [(miny + maxy) / 2], crs)[0]
    side = int(round(maxx - minx))
    name_ko = args.name_ko or f"{args.station} 부근 하도 {side} m 구간(면적 전용)"
    note_ko = args.note_ko or (
        f"{args.station} 수위관측소 둘레 {side} m 구간의 수체 면적만 센다. 위성 수위 산출 없음(AOI·DEM 미구성)."
    )
    return {
        "name_ko": name_ko,
        "gauge_station": args.station,
        "obscd": args.obscd,
        "river": args.river,
        "crs": crs,
        "bbox_epsg32652": [minx, miny, maxx, maxy],
        "bbox_lonlat": corners,
        "center_lonlat": center,
        "anchor_lonlat": [round(args.lon, 6), round(args.lat, 6)],
        "snap_distance_m": None,
        "area_only": True,
        "note_ko": note_ko,
        "source": "scripts/add_area_only_location.py",
    }


def dump_like(original: str | None, payload: Any) -> str:
    """원래 파일의 들여쓰기·끝 개행을 따라 쓴다 — 손대지 않은 줄이 diff 에 나오지 않게."""

    for indent in (2, 1, None):
        for tail in ("\n", ""):
            if original is not None and json.dumps(json.loads(original), ensure_ascii=False, indent=indent) + tail == original:
                return json.dumps(payload, ensure_ascii=False, indent=indent) + tail
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def merge_records(existing: list[dict[str, Any]], loc_id: str, fresh: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """그 위치의 기록만 새 것으로 바꾼다(다른 위치 기록은 순서까지 그대로, 새 위치 기록은 날짜순으로 끝에)."""

    kept = [r for r in existing if str(r.get("loc_id")) != loc_id]
    return kept + sorted(fresh, key=lambda r: (str(r.get("date")), str(r.get("satellite"))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--region", required=True, help="내장 지역 id (regions/<id>)")
    parser.add_argument("--loc-id", required=True, help="위성 위치 id(영문 소문자)")
    parser.add_argument("--station", required=True, help="연결할 수위계 지점 id (gauge.stations 의 id)")
    parser.add_argument("--obscd", default=None, help="WAMIS 관측소 코드")
    parser.add_argument("--lon", type=float, required=True, help="지점 경도(WGS84)")
    parser.add_argument("--lat", type=float, required=True, help="지점 위도(WGS84)")
    parser.add_argument("--river", default=None)
    parser.add_argument("--size-m", type=float, default=600.0, help="구간 한 변(m). 기본 600")
    parser.add_argument("--name-ko", default=None)
    parser.add_argument("--note-ko", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    region_dir = REGIONS_DIR / args.region
    manifest_path = region_dir / "region.json"
    if not manifest_path.is_file():
        print(f"[오류] 내장 지역이 없습니다: {manifest_path}", file=sys.stderr)
        return 2
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_raw)
    satellite = manifest.setdefault("satellite", {})
    series_path = region_dir / ((manifest.get("gauge") or {}).get("series_file") or "gauge/series.json")
    series = json.loads(series_path.read_text(encoding="utf-8")) if series_path.is_file() else {}
    stations = {str(s.get("id")) for s in series.get("stations") or []}
    if args.station not in stations:
        print(f"[오류] 지역에 수위계 지점 '{args.station}' 이 없습니다(있는 지점: {sorted(stations)})", file=sys.stderr)
        return 2
    locations = satellite.setdefault("locations", {})
    current = locations.get(args.loc_id)
    if current is not None and not current.get("area_only"):
        print(f"[오류] '{args.loc_id}' 는 수위 산출 위치입니다. 면적 전용 위치로 덮어쓰지 않습니다.", file=sys.stderr)
        return 2
    location = build_location(args, str(manifest.get("crs") or "EPSG:32652"))
    locations[args.loc_id] = location

    scenes_path = region_dir / (satellite.get("scenes_file") or "satellite/scenes.json")
    scenes = json.loads(scenes_path.read_text(encoding="utf-8")).get("scenes") or [] if scenes_path.is_file() else []
    records, skipped = scene_area_records({args.loc_id: location}, scenes, root=ROOT)

    levels_path = region_dir / (satellite.get("levels_file") or "satellite/levels.json")
    levels_raw = levels_path.read_text(encoding="utf-8") if levels_path.is_file() else None
    levels = json.loads(levels_raw) if levels_raw is not None else {
        "schema": "watercast.satellite.levels/1", "region_id": args.region, "records": [], "note_ko": "",
    }
    levels["records"] = merge_records(list(levels.get("records") or []), args.loc_id, records)
    if LEVELS_NOTE_KO.strip() not in str(levels.get("note_ko") or ""):
        levels["note_ko"] = (str(levels.get("note_ko") or "").rstrip() + LEVELS_NOTE_KO).strip()

    print(f"[위치] {args.region}/{args.loc_id} 상자 {location['bbox_epsg32652']} 중심 {location['center_lonlat']}")
    for r in records:
        print(f"  {r['date']} {r['satellite']:<12} {r['water_area_km2']:.6f} km2 (구간 유효 {r['aoi_coverage'] * 100:.0f}%)")
    for s in skipped:
        print(f"  건너뜀 {s['scene_id']}: {s['reason']}")
    if args.dry_run:
        print("[dry-run] 파일을 바꾸지 않았습니다")
        return 0
    manifest_path.write_text(dump_like(manifest_raw, manifest), encoding="utf-8")
    levels_path.write_text(dump_like(levels_raw, levels), encoding="utf-8")
    print(f"[완료] 기록 {len(records)}건, 건너뜀 {len(skipped)}건 → {manifest_path.relative_to(ROOT)}, {levels_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
