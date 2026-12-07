"""면적 전용 위성 위치 — 수위는 내지 않고 고정 구간(상자) 안의 수체 면적만 세는 위치(2026-12-07).

`region.json` 의 `satellite.locations.<loc_id>` 에 ``"area_only": true`` 와 ``bbox_epsg32652`` 가 있으면 면적 전용 위치다.
WBMS ③ calc_wlwa 는 AOI·DEM 이 준비된 지점만 수위를 낸다. 수위계만 있는 지점(예: 금강1교)은 탐지 마스크에서
구간 안 수체 화소를 세어 `satellite/levels.json` 에 **수위 없는 기록**(``water_level_m: null``)으로 남긴다 —
관측 지점 표에 그 지점이 나오고 날짜별 수체 면적이 붙는다. 수위-면적 관계는 만들지 않는다.

마스크 값 규약은 공통 격자 면적(`scripts/build_common_frame_area.py`)과 같다: 1 = 물, 255(또는 파일 nodata) = 자료 없음.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

AREA_ONLY_PIXEL_M = 3.0  # 구간을 세는 격자 간격(m) — 내장 탐지 마스크의 원해상도
AREA_ONLY_MIN_COVERAGE = 0.95  # 구간의 유효 화소 비율이 이보다 낮으면 기록을 만들지 않는다(반쪽 면적을 온전한 값처럼 쓰지 않기)
AREA_ONLY_NOTE_KO = "면적 전용 위치 — 위성 수위 산출 없음. 탐지 마스크에서 구간 안 수체 화소를 센 면적"
REPO_ROOT = Path(__file__).resolve().parents[3]


def area_only_locations(locations: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """위치 표에서 면적 전용 위치만 — ``area_only`` 가 참이고 상자가 온전한 것."""

    out: dict[str, dict[str, Any]] = {}
    for loc_id, location in (locations or {}).items():
        if not isinstance(location, Mapping) or not location.get("area_only"):
            continue
        if _bbox(location) is None:
            continue
        out[str(loc_id)] = dict(location)
    return out


def _bbox(location: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    raw = location.get("bbox_epsg32652")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 4:
        return None
    try:
        minx, miny, maxx, maxy = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if not (maxx > minx and maxy > miny):
        return None
    return minx, miny, maxx, maxy


def resolve_mask_path(source_mask: Any, root: Path | None = None) -> Path | None:
    """장면의 ``source_mask`` 를 실제 경로로 — 상대경로는 저장소(앱) 루트 기준, 절대경로는 그대로. 파일이 없으면 None."""

    if not source_mask:
        return None
    path = Path(str(source_mask)).expanduser()
    if not path.is_absolute():
        path = (root or REPO_ROOT) / path
    return path if path.is_file() else None


def tile_water_area(mask_path: Path, bbox: Sequence[float], *, pixel_m: float = AREA_ONLY_PIXEL_M) -> dict[str, Any] | None:
    """마스크 GeoTIFF 에서 상자(EPSG:32652) 안 수체 면적을 센다.

    마스크를 상자 격자(``pixel_m`` 간격, 북향)로 최근접 재투영해 1 인 화소를 센다 — 같은 좌표계·같은 격자면 원 화소 그대로다.
    돌려주는 값: ``water_area_km2``·``aoi_coverage``(유효 화소 비율)·``pixel_m``. 좌표가 없는 파일, 읽을 수 없는 파일,
    rasterio 가 없는 환경은 None.
    """

    try:
        import rasterio  # noqa: PLC0415 - 선택 의존(원본 GeoTIFF 가 있을 때만 쓴다)
        from affine import Affine  # noqa: PLC0415
        from rasterio.warp import Resampling, reproject  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return None
    minx, miny, maxx, maxy = (float(v) for v in bbox)
    width = max(1, int(round((maxx - minx) / pixel_m)))
    height = max(1, int(round((maxy - miny) / pixel_m)))
    dst = np.full((height, width), 255, np.uint8)
    try:
        with rasterio.open(mask_path) as ds:
            if ds.crs is None:
                return None
            nodata = ds.nodata if ds.nodata is not None else 255
            reproject(
                ds.read(1), dst,
                src_transform=ds.transform, src_crs=ds.crs,
                dst_transform=Affine(pixel_m, 0.0, minx, 0.0, -pixel_m, maxy), dst_crs="EPSG:32652",
                src_nodata=nodata, dst_nodata=255, resampling=Resampling.nearest,
            )
    except Exception:  # noqa: BLE001 - 깨진 파일·좌표 변환 실패는 '셀 수 없음'
        return None
    valid = dst != 255
    coverage = float(valid.mean())
    water = int(np.count_nonzero(dst == 1))
    return {
        "water_area_km2": round(water * pixel_m * pixel_m / 1e6, 6),
        "aoi_coverage": round(coverage, 4),
        "pixel_m": pixel_m,
    }


def area_only_record(
    loc_id: str,
    location: Mapping[str, Any],
    *,
    date: str,
    satellite: str,
    mask_path: Path,
    source: str,
    extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """면적 전용 위치의 기록 하나. (기록, None) 또는 (None, 만들지 못한 사유)."""

    bbox = _bbox(location)
    if bbox is None:
        return None, "위치에 상자(bbox_epsg32652)가 없음"
    measured = tile_water_area(mask_path, bbox)
    if measured is None:
        return None, "마스크를 읽지 못함(좌표 없는 파일이거나 열 수 없음)"
    if measured["aoi_coverage"] < AREA_ONLY_MIN_COVERAGE:
        return None, f"마스크가 구간을 덮지 않음(유효 화소 {measured['aoi_coverage'] * 100:.0f}%)"
    record: dict[str, Any] = {
        "date": str(date)[:10],
        "loc_id": str(loc_id),
        "satellite": str(satellite),
        "water_level_m": None,
        "water_area_km2": measured["water_area_km2"],
        "corrected_water_level_m": None,
        "correction_mode": "none",
        "area_only": True,
        "aoi_coverage": measured["aoi_coverage"],
        "correction_note": AREA_ONLY_NOTE_KO,
        "source": source,
    }
    if extra:
        record.update({str(k): v for k, v in extra.items()})
    return record, None


def scene_area_records(
    locations: Mapping[str, Mapping[str, Any]],
    scenes: Sequence[Mapping[str, Any]],
    *,
    root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """장면 목록 × 면적 전용 위치 → (기록 목록, 건너뛴 목록[{scene_id, loc_id, reason}])."""

    targets = area_only_locations(locations)
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for scene in scenes:
        scene_id = str(scene.get("scene_id") or "")
        date = str(scene.get("date") or "")[:10]
        sensor = str(scene.get("sensor") or "")
        if not targets or not date or not sensor:
            continue
        source_mask = scene.get("source_mask")
        mask_path = resolve_mask_path(source_mask, root) if scene.get("detection_available", True) else None
        for loc_id, location in targets.items():
            if mask_path is None:
                skipped.append({"scene_id": scene_id, "loc_id": loc_id, "reason": "탐지 마스크 파일이 없음"})
                continue
            record, reason = area_only_record(
                loc_id, location, date=date, satellite=sensor, mask_path=mask_path, source=str(source_mask),
            )
            if record is None:
                skipped.append({"scene_id": scene_id, "loc_id": loc_id, "reason": reason})
            else:
                records.append(record)
    return records, skipped
