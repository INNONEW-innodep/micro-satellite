"""새 영상이 들어오는 길목의 두 가지 — 탐지 전 입력 규격 확인, SAR 날짜별 정렬 DEM 자동 생성.

* 탐지 모델은 ① 전처리 규격(SAR 1밴드, 광학 4밴드, EPSG:32652)만 받는다. 규격이 아닌 영상은 탐지 전에 멈춘다.
* 부산 ICEYE 는 장면 격자에 맞춘 날짜별 DEM 이 있어야 ③ 위성 수위가 돈다. 없는 날짜는 NGII 3 m DEM 을 장면 격자로 옮겨 만든다.

test_scene_pipeline 의 토이 지역·가짜 도커 경계(GeoFakeRunner)를 그대로 쓴다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.app.pipeline.steps import (
    DEM_ALIGN_SOURCE,
    DEM_ALIGNED_WARNING,
    pre_image_problems,
    same_grid,
    write_aligned_dem,
)
from backend.tests.test_gauge import _geotiff_bytes
from backend.tests.test_scene_pipeline import REGION_ID, _app, _seed_iceye_dem, _steps, _wait
from backend.tests.test_scene_region_ids import SCENE_ORIGIN, _raster
from backend.tests.test_wbms import _arg, _mounts

rasterio = pytest.importorskip("rasterio")
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import reproject  # noqa: E402


# ── 탐지 전 입력 규격 확인 ────────────────────────────────────────────────────────────


def test_pre_image_check_tells_what_is_wrong_and_which_converter_to_run(tmp_path: Path) -> None:
    assert pre_image_problems(_raster(tmp_path / "sar.tif"), "SAR") == ([], [])
    assert pre_image_problems(_raster(tmp_path / "optic.tif", bands=4), "OPTIC") == ([], [])

    errors, notes = pre_image_problems(_raster(tmp_path / "rgb.tif", bands=3), "SAR")
    assert len(errors) == 1 and "밴드가 3개" in errors[0] and "1밴드" in errors[0] and "umbra_sicd_to_pre.py" in errors[0] and notes == []
    errors, _ = pre_image_problems(_raster(tmp_path / "planet8.tif", bands=8), "OPTIC")
    assert "밴드가 8개" in errors[0] and "4밴드" in errors[0] and "planet_composite_to_pre.py" in errors[0]

    lonlat = _raster(tmp_path / "lonlat.tif", crs="EPSG:4326", pixel=0.00003, origin=(128.99, 35.2))
    errors, _ = pre_image_problems(lonlat, "SAR")
    assert len(errors) == 1 and "경위도" in errors[0] and "EPSG:32652" in errors[0]
    with pytest.warns(rasterio.errors.NotGeoreferencedWarning):
        bare = _raster(tmp_path / "bare.tif", crs=None, pixel=1.0, origin=(0.0, 0.0))
        errors, _ = pre_image_problems(bare, "SAR")
    assert any("좌표계가 없음" in e for e in errors)
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"not a tiff at all")
    errors, _ = pre_image_problems(broken, "SAR")
    assert len(errors) == 1 and "읽지 못함" in errors[0]

    # 돌 수는 있는 차이는 막지 않고 알리기만 한다
    errors, notes = pre_image_problems(_raster(tmp_path / "tm.tif", crs="EPSG:5186"), "SAR")
    assert errors == [] and len(notes) == 1 and "EPSG:5186" in notes[0]
    errors, notes = pre_image_problems(_raster(tmp_path / "coarse.tif", pixel=10.0), "SAR")
    assert errors == [] and len(notes) == 1 and "10.00 m" in notes[0]


def test_wrong_band_count_stops_before_detection_but_not_when_a_mask_comes_with_it(tmp_path: Path) -> None:
    client, runner, *_ = _app(tmp_path)
    planet8 = _raster(tmp_path / "planet8.tif", bands=8).read_bytes()
    form = {"region_id": REGION_ID, "sensor": "planet", "image_date": "20200305"}
    response = client.post("/api/v1/scenes", data=form, files={"pre_file": ("composite.tif", planet8, "image/tiff")})
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200305_PlanetScope")
    assert payload["status"] == "failed" and payload["error"].startswith("장면 등록 실패")
    assert "밴드가 8개" in payload["error"] and "planet_composite_to_pre.py" in payload["error"]
    steps = _steps(payload)
    assert steps["register"]["status"] == "failed" and steps["detect"]["status"] == "skipped"
    assert runner.calls == [], "규격이 아닌 영상으로 탐지 컨테이너를 띄우지 않는다"

    # 마스크를 같이 주면 탐지를 돌리지 않으니 영상 규격을 따지지 않는다(사진으로만 쓴다)
    mask = _geotiff_bytes(tmp_path, "mask.tif", mask=True)
    response = client.post("/api/v1/scenes", data=form, files={"pre_file": ("composite.tif", planet8, "image/tiff"), "mask_file": ("mask.tif", mask, "image/tiff")})
    assert response.status_code == 202, response.text
    assert _wait(client, "20200305_PlanetScope")["status"] == "done"


def test_off_spec_pixel_size_runs_with_a_warning(tmp_path: Path) -> None:
    client, _runner, *_ = _app(tmp_path)
    coarse = _raster(tmp_path / "coarse.tif", pixel=10.0).read_bytes()
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": REGION_ID, "sensor": "ICEYE", "image_date": "20200418"},
        files={"pre_file": ("pre.tif", coarse, "image/tiff")},
    )
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200418_ICEYE")
    assert payload["status"] == "done", payload
    assert any("화소가 10.00 m" in w for w in payload["warnings"]), payload["warnings"]


# ── SAR 날짜별 정렬 DEM ───────────────────────────────────────────────────────────────


def _base_dem(path: Path) -> Path:
    """장면보다 넓고 격자가 반 화소 어긋난 3 m DEM — 왼쪽 위 귀퉁이는 nodata."""

    path.parent.mkdir(parents=True, exist_ok=True)
    size = 100
    yy, xx = np.mgrid[0:size, 0:size]
    data = (10.0 + 0.05 * xx + 0.11 * yy + 0.5 * np.sin(xx / 4.0)).astype(np.float32)
    data[:22, :22] = -9999.0
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=1, dtype="float32", crs="EPSG:32652",
                       transform=from_origin(329_950.5, 3_910_061.5, 3.0, 3.0), nodata=-9999.0) as ds:
        ds.write(data, 1)
    return path


def test_aligned_dem_matches_a_plain_bilinear_warp_onto_the_scene_grid(tmp_path: Path) -> None:
    source = _base_dem(tmp_path / "base.tif")
    scene = tmp_path / "scene.tif"
    scene.write_bytes(_geotiff_bytes(tmp_path, "scene_src.tif", mask=True))
    target = write_aligned_dem(source, scene, tmp_path / "out" / "20200418_DEM_32652.tif")
    assert same_grid(target, scene) and not same_grid(target, source)
    assert not list(target.parent.glob("*.part")), "쓰다 만 파일을 남기지 않는다"
    with rasterio.open(source) as src, rasterio.open(scene) as ref, rasterio.open(target) as out:
        assert out.dtypes == ("float32",) and out.nodata == -9999.0 and out.crs == ref.crs
        expected = np.full((ref.height, ref.width), -9999.0, dtype=np.float32)
        reproject(rasterio.band(src, 1), expected, dst_transform=ref.transform, dst_crs=ref.crs,
                  src_nodata=-9999.0, dst_nodata=-9999.0, resampling=Resampling.bilinear)
        got = out.read(1)
    assert np.array_equal(got == -9999.0, expected == -9999.0)
    assert (got == -9999.0).any() and (got != -9999.0).mean() > 0.9  # 귀퉁이 nodata 가 넘어오고 나머지는 값이 있다
    assert np.allclose(got, expected, atol=1e-4)


def test_new_iceye_date_gets_its_dem_built_and_the_level_step_runs(tmp_path: Path) -> None:
    client, runner, _settings, wbms_settings = _app(tmp_path)
    _base_dem(wbms_settings.aux_dir / DEM_ALIGN_SOURCE["busan"])
    form = {"region_id": REGION_ID, "sensor": "ICEYE", "image_date": "20200418"}
    pre = _geotiff_bytes(tmp_path, "pre.tif")
    response = client.post("/api/v1/scenes", data=form, files={"pre_file": ("pre.tif", pre, "image/tiff")})
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200418_ICEYE")
    assert payload["status"] == "done", payload
    assert _steps(payload)["levels"]["status"] == "done", _steps(payload)["levels"]
    assert DEM_ALIGNED_WARNING in payload["warnings"]

    wlwa = [c for c in runner.calls if "/WBMS/wbms_modules/calc_wlwa.py" in c]
    assert wlwa and all(_arg(c, "--dem") == "/dem" for c in wlwa)
    dem_dir = _mounts(wlwa[0])["/dem"]
    assert [p.name for p in dem_dir.iterdir()] == ["20200418_DEM_32652.tif"], "모듈이 찾는 이름 하나만 둔다"
    built = dem_dir / "20200418_DEM_32652.tif"
    with rasterio.open(built) as dem:
        assert dem.transform == from_origin(*SCENE_ORIGIN, 3.0, 3.0) and (dem.width, dem.height) == (64, 64)
        assert dem.crs.to_string() == "EPSG:32652" and dem.nodata == -9999.0
    assert not (wbms_settings.aux_dir / "DEM_busan_ngii3m" / "icegrid").exists(), "인수 자료 폴더에는 쓰지 않는다"

    # 같은 장면을 다시 돌리면 만들어 둔 것을 그대로 쓴다
    stamp = built.stat().st_mtime_ns
    assert client.post("/api/v1/scenes", data=form, files={"pre_file": ("pre.tif", pre, "image/tiff")}).status_code == 202
    assert _steps(_wait(client, "20200418_ICEYE"))["levels"]["status"] == "done"
    assert built.stat().st_mtime_ns == stamp


def test_handed_over_dated_dem_is_used_as_is_and_missing_base_dem_skips_levels(tmp_path: Path) -> None:
    client, runner, _settings, wbms_settings = _app(tmp_path)
    _seed_iceye_dem(wbms_settings, "20200416")
    pre = _geotiff_bytes(tmp_path, "pre.tif")

    def run(day: str) -> dict:
        response = client.post("/api/v1/scenes", data={"region_id": REGION_ID, "sensor": "ICEYE", "image_date": day},
                               files={"pre_file": ("pre.tif", pre, "image/tiff")})
        assert response.status_code == 202, response.text
        return _wait(client, f"{day}_ICEYE")

    handed = run("20200416")
    assert _steps(handed)["levels"]["status"] == "done" and DEM_ALIGNED_WARNING not in handed["warnings"]
    wlwa = [c for c in runner.calls if "/WBMS/wbms_modules/calc_wlwa.py" in c]
    assert all(_arg(c, "--dem") == "/aux/DEM_busan_ngii3m/icegrid" and "/dem" not in _mounts(c) for c in wlwa)

    # 날짜별 DEM 도, 장면 격자로 옮길 원본 DEM 도 없으면 ③ 만 건너뛴다(탐지·면적·납품은 끝까지 간다)
    missing = run("20200418")
    steps = _steps(missing)
    assert missing["status"] == "done" and steps["levels"]["status"] == "skipped"
    assert "날짜별 정렬 DEM 없음" in steps["levels"]["detail"] and "원본 DEM 도 없음" in steps["levels"]["detail"]
    assert steps["detect"]["status"] == "done" and steps["deliver"]["status"] == "done"
