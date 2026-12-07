from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .inputs import GeoReference

try:
    import rasterio
    from affine import Affine
except ImportError:  # pragma: no cover - Pillow writes a plain TIFF fallback
    rasterio = None  # type: ignore[assignment]
    Affine = None  # type: ignore[assignment]


def write_mask_artifacts(
    directory: Path,
    mask: np.ndarray,
    horizon: int,
    geo_reference: GeoReference | None,
) -> tuple[Path, Path, Path]:
    stem = f"mask_{horizon:03d}"
    npy_path = directory / f"{stem}.npy"
    png_path = directory / f"{stem}.png"
    tif_path = directory / f"{stem}.tif"
    binary = (mask > 0).astype(np.uint8)
    np.save(npy_path, binary, allow_pickle=False)
    image_values = binary * np.uint8(255)
    Image.fromarray(image_values, mode="L").save(png_path, format="PNG")
    _write_tiff(tif_path, binary, geo_reference)
    return npy_path, png_path, tif_path


MAP_PREVIEW_MAX_PX = 2048  # 지도용 미리보기의 긴 변 상한


def write_map_preview(
    directory: Path,
    mask: np.ndarray,
    horizon: int,
    geo_reference: GeoReference | None,
    bounds_wgs84: tuple[float, float, float, float] | None,
) -> Path | None:
    """예측 마스크를 **북향 경위도(EPSG:4326) 격자**로 옮긴 미리보기 PNG(`mask_NNN_map.png`, 0/255).

    그림의 네 변이 곧 ``bounds_wgs84``([서, 남, 동, 북])라서 지도 화면이 그 범위에 그대로 얹을 수 있다. 프레임 격자(투영좌표)
    PNG 를 경위도 사각형에 얹으면 자오선 수렴만큼 기울어 모서리에서 수백 m 어긋난다 — 그것을 없애는 사본이다.
    화소 크기는 프레임 화소와 비슷하게 잡는다. 좌표가 없거나 rasterio 가 없으면 만들지 않는다(None).
    """

    if geo_reference is None or bounds_wgs84 is None or rasterio is None or Affine is None:
        return None
    try:
        from rasterio.warp import Resampling, reproject  # noqa: PLC0415

        west, south, east, north = (float(v) for v in bounds_wgs84)
        if not (east > west and north > south):
            return None
        pixel_m = max(abs(float(geo_reference.transform[0])), abs(float(geo_reference.transform[4])), 1e-6)
        mid_lat = np.deg2rad((south + north) / 2.0)
        width = int(round((east - west) * 111_320.0 * float(np.cos(mid_lat)) / pixel_m))
        height = int(round((north - south) * 110_574.0 / pixel_m))
        width = min(max(width, 1), MAP_PREVIEW_MAX_PX)
        height = min(max(height, 1), MAP_PREVIEW_MAX_PX)
        target = np.zeros((height, width), np.uint8)
        reproject(
            (mask > 0).astype(np.uint8), target,
            src_transform=Affine(*geo_reference.transform), src_crs=geo_reference.crs,
            dst_transform=Affine((east - west) / width, 0.0, west, 0.0, -(north - south) / height, north),
            dst_crs="EPSG:4326", resampling=Resampling.nearest,
        )
    except Exception:  # noqa: BLE001 - 지도용 사본은 부가 산출이다. 못 만들어도 예측은 그대로 나간다
        return None
    path = directory / f"mask_{horizon:03d}_map.png"
    Image.fromarray(target * np.uint8(255), mode="L").save(path, format="PNG")
    return path


def _write_tiff(path: Path, values: np.ndarray, reference: GeoReference | None) -> None:
    if reference is None or rasterio is None or Affine is None:
        Image.fromarray(values, mode="L").save(path, format="TIFF")
        return
    transform = Affine(*reference.transform)
    with rasterio.open(
        path,
        mode="w",
        driver="GTiff",
        height=reference.height,
        width=reference.width,
        count=1,
        dtype="uint8",
        crs=reference.crs,
        transform=transform,
        compress="deflate",
    ) as dataset:
        dataset.write(values, 1)
