"""장면 기록은 (지역, 장면 id) 로 따로 둔다 — 같은 날 같은 센서 영상이 두 지역에 와도 서로 가리지 않는다.

장면 id 는 ``<yyyymmdd>_<센서>`` 라 지역이 달라도 같을 수 있다(예: 같은 날 PlanetScope 가 부산·대청에 온 경우).
예전에는 장면 id 하나에 기록 하나만 두어, 나중에 접수된 지역이 먼저 것을 가리고 다른 지역이 도는 동안 409 가 났다.
조회·파일 받기는 ``?region_id=`` 로 지역을 고른다(안 주면 나중에 접수된 쪽).

test_scene_pipeline 의 토이 지역·가짜 도커 경계(GeoFakeRunner)를 그대로 쓴다.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.pipeline import install_pipeline
from backend.tests.test_gauge import _geotiff_bytes
from backend.tests.test_scene_pipeline import (
    DCD_REGION_ID,
    PLAIN_REGION_ID,
    REGION_ID,
    GeoFakeRunner,
    _app,
)

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

SCENE_ORIGIN = (330_000.0, 3_910_000.0)  # test_gauge._geotiff_bytes 의 좌상(64×64 화소, 3 m)


def _raster(path: Path, *, bands: int = 1, crs: str | None = "EPSG:32652", pixel: float = 3.0, size: int = 64,
            origin: tuple[float, float] = SCENE_ORIGIN) -> Path:
    yy, xx = np.mgrid[0:size, 0:size]
    data = np.stack([(0.1 * (b + 1) + xx / (10.0 * size) + yy / (20.0 * size)).astype(np.float32) for b in range(bands)])
    profile = {"driver": "GTiff", "height": size, "width": size, "count": bands, "dtype": "float32",
               "transform": from_origin(origin[0], origin[1], pixel, pixel)}
    if crs:
        profile["crs"] = crs
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(data)
    return path


def _wait_in(client: TestClient, scene_id: str, region_id: str, deadline_s: float = 60.0) -> dict:
    end = time.monotonic() + deadline_s
    payload: dict = {}
    while time.monotonic() < end:
        payload = client.get(f"/api/v1/scenes/{scene_id}", params={"region_id": region_id}).json()
        if payload.get("status") in ("done", "failed"):
            return payload
        time.sleep(0.03)
    pytest.fail(f"scene {scene_id} of {region_id} did not finish within {deadline_s}s: {payload}")


def _post_masked(client: TestClient, tmp_path: Path, region_id: str, day: str) -> dict:
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": region_id, "sensor": "planet", "image_date": day},
        files={
            "pre_file": ("pre.tif", _geotiff_bytes(tmp_path, f"pre_{region_id}_{day}.tif"), "image/tiff"),
            "mask_file": ("mask.tif", _geotiff_bytes(tmp_path, f"mask_{region_id}_{day}.tif", mask=True), "image/tiff"),
        },
    )
    assert response.status_code == 202, response.text
    return response.json()


# ── 같은 장면 id 가 두 지역에 있을 때 ────────────────────────────────────────────────────


def test_same_day_same_sensor_scenes_of_two_regions_are_kept_apart(tmp_path: Path) -> None:
    client, _runner, settings, wbms_settings = _app(tmp_path)
    scene_id = "20200301_PlanetScope"
    first = _post_masked(client, tmp_path, REGION_ID, "20200301")
    assert _wait_in(client, scene_id, REGION_ID)["status"] == "done"
    second = _post_masked(client, tmp_path, DCD_REGION_ID, "20200301")
    assert second["scene_id"] == first["scene_id"] == scene_id and second["status_url"] == first["status_url"]
    assert _wait_in(client, scene_id, DCD_REGION_ID)["status"] == "done"

    listed = client.get("/api/v1/scenes").json()["items"]
    assert {(i["region_id"], i["scene_id"]) for i in listed} >= {(REGION_ID, scene_id), (DCD_REGION_ID, scene_id)}
    busan = client.get(f"/api/v1/scenes/{scene_id}", params={"region_id": REGION_ID}).json()
    dcd = client.get(f"/api/v1/scenes/{scene_id}", params={"region_id": DCD_REGION_ID}).json()
    assert busan["region_id"] == REGION_ID and busan["pipeline_id"] == first["pipeline_id"]
    assert dcd["region_id"] == DCD_REGION_ID and dcd["pipeline_id"] == second["pipeline_id"]
    assert busan["same_id_regions"] == dcd["same_id_regions"] == sorted([REGION_ID, DCD_REGION_ID])
    # 지역을 안 주면 나중에 접수된 쪽
    assert client.get(f"/api/v1/scenes/{scene_id}").json()["pipeline_id"] == second["pipeline_id"]
    assert client.get(f"/api/v1/scenes/{scene_id}", params={"region_id": PLAIN_REGION_ID}).status_code == 404
    # 파일도 지역별 폴더에서 나온다
    for region_id in (REGION_ID, DCD_REGION_ID):
        doc = client.get(f"/api/v1/scenes/{scene_id}/files/levels.json", params={"region_id": region_id})
        assert doc.status_code == 200 and doc.json()["region_id"] == region_id
    assert client.get(f"/api/v1/scenes/{scene_id}/files/levels.json", params={"region_id": PLAIN_REGION_ID}).status_code == 404

    # 한 지역만 다시 올리면 그 지역 기록만 바뀐다
    again = _post_masked(client, tmp_path, REGION_ID, "20200301")
    assert again["pipeline_id"] != first["pipeline_id"]
    assert _wait_in(client, scene_id, REGION_ID)["pipeline_id"] == again["pipeline_id"]
    assert client.get(f"/api/v1/scenes/{scene_id}", params={"region_id": DCD_REGION_ID}).json()["pipeline_id"] == second["pipeline_id"]

    # 재기동 뒤에도 두 기록이 다 남는다(예전에는 한쪽이 다른 쪽을 가렸다)
    app = create_app(settings, wbms_settings)
    runner = GeoFakeRunner(tmp_path)
    app.state.wbms_segmentation.runner = runner
    app.state.wbms_fusion.runner = runner
    install_pipeline(app, poll_s=0.02)
    restarted = TestClient(app)
    assert restarted.get(f"/api/v1/scenes/{scene_id}", params={"region_id": REGION_ID}).json()["pipeline_id"] == again["pipeline_id"]
    assert restarted.get(f"/api/v1/scenes/{scene_id}", params={"region_id": DCD_REGION_ID}).json()["pipeline_id"] == second["pipeline_id"]
    pairs = [(i["region_id"], i["scene_id"]) for i in restarted.get("/api/v1/scenes").json()["items"] if i["scene_id"] == scene_id]
    assert sorted(pairs) == sorted([(REGION_ID, scene_id), (DCD_REGION_ID, scene_id)])


def test_a_running_scene_blocks_resubmission_only_in_its_own_region(tmp_path: Path) -> None:
    client, runner, *_ = _app(tmp_path)
    runner.block = threading.Event()
    scene_id = "20200302_PlanetScope"
    optic = _raster(tmp_path / "optic4.tif", bands=4).read_bytes()
    form = {"region_id": REGION_ID, "sensor": "planet", "image_date": "20200302"}
    running = client.post("/api/v1/scenes", data=form, files={"pre_file": ("pre.tif", optic, "image/tiff")})
    assert running.status_code == 202, running.text
    # 다른 지역의 같은 장면 id 는 받는다(예전에는 409 였다) — 처리는 한 줄로 서므로 앞 장면 뒤에 대기한다
    other = _post_masked(client, tmp_path, DCD_REGION_ID, "20200302")
    assert other["pipeline_id"] != running.json()["pipeline_id"]
    assert client.get(f"/api/v1/scenes/{scene_id}", params={"region_id": DCD_REGION_ID}).json()["status"] in ("queued", "running")
    # 같은 지역의 재제출만 막는다
    duplicate = client.post("/api/v1/scenes", data=form, files={"pre_file": ("pre.tif", optic, "image/tiff")})
    assert duplicate.status_code == 409 and "진행 중" in duplicate.json()["detail"]
    runner.block.set()
    assert _wait_in(client, scene_id, REGION_ID)["status"] == "done"
    assert _wait_in(client, scene_id, DCD_REGION_ID)["status"] == "done"
