"""WBMS v2(2026-12-14 전달판) 연동 — 엔진 판별·카탈로그 덧씌움·② 붙임 자리·④ 게이트 어댑터·파이프라인 ③ · ④.

도커 경계는 넘지 않는다. test_wbms 의 FakeRunner 와 test_scene_pipeline 의 GeoFakeRunner 위에 v2 모듈의
산출 꼴(③ 의 장면 전체 면적·창 안 물 화소 수, ④ 의 FUSED_<TB>_<지점>.json)을 흉내 낸 대역을 얹는다.
옛 엔진(wbms:0.13)의 동작은 기존 시험이 그대로 지킨다.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.adapters.wbms_gate import GATE_STATUS_MISSING, WbmsGateAdapter
from backend.app.adapters.wbms_segmentation import WbmsExecutionError, WbmsInputError
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.pipeline import install_pipeline
from backend.app.pipeline.steps import (
    AREA_ONLY_SCENE_NOTE,
    LSMAP_MISSING_WARNING,
    apply_gate_correction,
    inherit_level_correction,
    pre_image_problems,
)
from backend.app.wbms.catalog import default_catalog
from backend.app.wbms.config import ENGINE_LEGACY, ENGINE_V2, WbmsSettings, detect_engine
from backend.app.wbms.runner import CommandResult, docker_prefix
from backend.tests.test_gauge import _geotiff_bytes
from backend.tests.test_scene_pipeline import (
    DCD_REGION_ID,
    REGION_ID,
    GeoFakeRunner,
    _sar_pre_with_nodata,
    _steps,
    _wait,
    _write_regions,
)
from backend.tests.test_wbms import _arg, _mounts, clean_runner, make_wbms_settings  # noqa: F401 - 픽스처 재사용

V2_SENSOR_NAMES = {"iceye": "ICEYE", "planet": "PlanetScope", "umbra": "Umbra"}
TB_CODES = {"busan": "Busan", "dcd": "DCD"}
BUSAN_STATIONS = ["gimhae", "yangsan", "hupo", "jeongcheon", "hagueon_in"]
GATE_EL_M = 0.80       # 대역 ④ 가 내는 보정 수위(관측소 EL)
BUSAN_GDT_M = -1.0     # 대역 ④ 가 적는 부산 지점의 수위표 영점 표고 → 읽음값 = EL − 영점 = 1.80
WINDOW_PIXELS = 4000   # 대역 ③ 의 창 안 물 화소 수 → 3 m 화소면 0.036 km²


def make_v2_settings(tmp_path: Path) -> WbmsSettings:
    """옛 픽스처 위에 v2 기준 폴더(모델·지형·부산 마스크)와 v2 전용 산출 폴더를 얹는다."""

    ref = tmp_path / "ref"
    for sub, names in {
        "model": ("WBMS_SAR_ICEYE.h5", "WBMS_Optic_PlanetScope.h5", "Umbra_AUG_AttnUnet_class_iou_max_notestsample_v3.h5"),
        "03_dem": ("ngii_busan_32652_3m_topofilled.tif",),
        "03_mask": ("busan_20200416_mask3_utm.tif",),
    }.items():
        (ref / sub).mkdir(parents=True)
        for name in names:
            (ref / sub / name).write_bytes(b"x")
    return dataclasses.replace(
        make_wbms_settings(tmp_path),
        docker_image="wbms:v2", engine=ENGINE_V2, v2_ref_dir=ref,
        wb_output_dir=tmp_path / "wb_v2", fusion_work_dir=tmp_path / "fusion_v2", product_dir=tmp_path / "products",
    )


def seed_wb(settings: WbmsSettings, name: str, *, status: str = "COMPLETE", folder: str | None = None) -> Path:
    """수체 지도 폴더에 완료 표지가 붙은 지도 하나를 놓는다 — name 은 ``WB_<TB>_<위성>_<시각>``."""

    date = name.rsplit("_", 1)[1][:8]
    scene_dir = settings.wb_output_dir / (folder or f"{date[:4]}/{date}")
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / f"{name}.tif").write_bytes(b"wb")
    (scene_dir / f"{name}_qc.json").write_text(json.dumps({"base": name, "status": status}), encoding="utf-8")
    return scene_dir / f"{name}.tif"


class V2FakeRunner(GeoFakeRunner):
    """v2 모듈 대역 — ② 는 센서별 표기(Umbra 포함), ③ 은 v2 필드, ④ 는 장면마다 한 줄씩 낸다."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.gate_failures: dict[str, str] = {}   # 지점 → 실패 사유(그 지점만 실패, 종료 2)
        self.gate_returncode: int | None = None   # 실행 전체 실패를 흉내 낼 때
        self.gate_run_id = "20261215T000000Z_test"
        self.gate_marker_run_id: str | None = None  # 완료 표지에 다른 실행 번호를 적어 옛 산출을 흉내 낸다
        self.acq_stamp = "000000"
        self.detect_pre_meta: list[dict] = []     # ② 가 입력 옆에서 읽은 전처리 설명 파일

    def run(self, argv: list[str], timeout_s: float) -> CommandResult:
        if "/WBMS/wbms_modules/Correct.py" in argv:
            self.calls.append(list(argv))
            return self._fake_gate(argv)
        return super().run(argv, timeout_s)

    def _fake_detect_water(self, argv: list[str]) -> None:
        out_host = _mounts(argv)[_arg(argv, "--output_dir")]
        image_date = _arg(argv, "--image_date")
        sensor_name = V2_SENSOR_NAMES[_arg(argv, "--sensor")]
        container_dir, _, input_name = _arg(argv, "--input").rpartition("/")
        pre_meta = _mounts(argv)[container_dir] / (Path(input_name).stem + "_meta.json")
        self.detect_pre_meta.append(json.loads(pre_meta.read_text(encoding="utf-8")) if pre_meta.is_file() else {})
        base = f"WB_{TB_CODES[_arg(argv, '--testbed')]}_{sensor_name}_{image_date}T{self.acq_stamp}"
        scene_dir = out_host / image_date[:4] / image_date
        scene_dir.mkdir(parents=True, exist_ok=True)
        (scene_dir / f"{base}.tif").write_bytes(_geotiff_bytes(self.tmp_path, f"fake_{base}.tif", mask=True))
        (scene_dir / f"{base}_meta.json").write_text(json.dumps({"Entry": {"date": image_date}}), encoding="utf-8")
        qc = {"base": base, "status": "COMPLETE", "input": {"path": _arg(argv, "--input")}, "runtime": {"elapsed_s": 1.0}}
        (scene_dir / f"{base}_qc.json").write_text(json.dumps(qc), encoding="utf-8")

    def _fake_wlwa(self, argv: list[str]) -> None:
        mounts = _mounts(argv)
        testbed = _arg(argv, "--testbed")
        tb = TB_CODES[testbed]
        sensor_name = V2_SENSOR_NAMES[_arg(argv, "--sensor")]
        wb_qc = [p for p in sorted(mounts["/wb"].glob("**/WB_*_qc.json")) if p.name.startswith(f"WB_{tb}_{sensor_name}_")]
        self.wlwa_inputs.append([p.name for p in wb_qc])
        if not wb_qc:
            return
        loc, start, end = _arg(argv, "--loc_id"), _arg(argv, "--start_date"), _arg(argv, "--end_date")
        base = json.loads(wb_qc[0].read_text(encoding="utf-8"))["base"]
        stem = f"WLWA_{tb}_{sensor_name}_{loc}_{start}_{end}"
        pixel = 0.5 if sensor_name == "Umbra" else 3.0
        doc = {"records": [{
            "testbed": testbed, "satellite": sensor_name, "date": start, "water_level_m": self.wlwa_level,
            "water_area_km2": 51.35, "valid_area_km2": 400.0, "n_water_pixels": WINDOW_PIXELS, "pixel_size_m": pixel,
            "quality": "normal", "source_wb": f"{base}.tif",
        }]}
        (mounts["/out"] / f"{stem}.json").write_text(json.dumps(doc), encoding="utf-8")
        (mounts["/out"] / f"{stem}_qc.json").write_text(json.dumps({"base": stem, "status": "COMPLETE"}), encoding="utf-8")

    def _fake_gate(self, argv: list[str]) -> CommandResult:
        if self.gate_returncode is not None:
            return CommandResult(returncode=self.gate_returncode, stdout="", stderr="INPUT_NOT_FOUND", elapsed_s=0.1)
        mounts = _mounts(argv)
        testbed = _arg(argv, "--testbed")
        code = TB_CODES[testbed]
        out = mounts["/out"]
        scenes = sorted(Path(container).stem for container in mounts if container.startswith("/wb/"))
        for loc in _arg(argv, "--loc_id").split(","):
            stem = f"FUSED_{code}_{loc}"
            if loc in self.gate_failures:
                marker = {"base": stem, "status": "FAILED", "reason": self.gate_failures[loc], "error": "대역 실패", "run_id": self.gate_run_id}
                (out / f"{stem}_qc.json").write_text(json.dumps(marker), encoding="utf-8")
                continue
            records = []
            for scene in scenes:
                _wb, _tb, sat, stamp = scene.split("_")
                records.append({
                    "scene_key": f"{sat}_{stamp}Z", "source_wb": f"/wb/{scene}.tif", "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}",
                    "water_level_m": self.wlwa_level, "corrected_water_level_m": GATE_EL_M,
                    "gdt_used": BUSAN_GDT_M if testbed == "busan" else None,
                    "baseline_b_m": 0.7, "check_gauge_el_m": 0.82, "check_error_m": -0.02, "trust": 0.995, "n_history": len(scenes),
                })
            doc = {"schema": "wbms.fusion.gate/1", "run_id": self.gate_run_id, "correction_mode": "gauged",
                   "validation_status": "validated_13st_reduced", "check_summary": {"n_checked": len(records)}, "records": records}
            (out / f"{stem}.json").write_text(json.dumps(doc), encoding="utf-8")
            marker = {"base": stem, "status": "COMPLETE", "runtime": {"run_id": self.gate_marker_run_id or self.gate_run_id}}
            (out / f"{stem}_qc.json").write_text(json.dumps(marker), encoding="utf-8")
        done = {"type": "done", "status": "success", "exit_code": 0, "run_id": self.gate_run_id}
        return CommandResult(returncode=2 if self.gate_failures else 0, stdout=json.dumps(done) + "\n", stderr="", elapsed_s=0.3)


def _gate(tmp_path: Path) -> tuple[WbmsGateAdapter, V2FakeRunner, WbmsSettings]:
    settings = make_v2_settings(tmp_path)
    runner = V2FakeRunner(tmp_path)
    return WbmsGateAdapter(settings, runner), runner, settings


def _app_v2(tmp_path: Path):
    builtin = tmp_path / "builtin"
    _write_regions(builtin)
    wbms_settings = make_v2_settings(tmp_path)
    settings = Settings(result_dir=tmp_path / "results", regions_dir=builtin, regions_user_dir=tmp_path / "user")
    app = create_app(settings, wbms_settings)
    runner = V2FakeRunner(tmp_path)
    app.state.wbms_segmentation.runner = runner
    app.state.wbms_fusion.runner = runner
    app.state.wbms_gate.runner = runner
    install_pipeline(app, poll_s=0.02)
    return TestClient(app), runner, wbms_settings


def _levels(tmp_path: Path, region_id: str) -> dict:
    return json.loads((tmp_path / "user" / region_id / "satellite" / "levels.json").read_text(encoding="utf-8"))


# ── 엔진 판별 · 설정 ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("image", "override", "expected"), [
    ("wbms:0.13", None, ENGINE_LEGACY),
    ("wbms:0.14", None, ENGINE_LEGACY),
    ("wbms", None, ENGINE_LEGACY),
    ("wbms:latest", None, ENGINE_LEGACY),
    ("wbms:v2", None, ENGINE_V2),
    ("wbms:0.24", None, ENGINE_V2),
    ("registry.local:5000/team/wbms:0.24", None, ENGINE_V2),
    ("registry.local:5000/team/wbms", None, ENGINE_LEGACY),
    ("wbms:v2", "legacy", ENGINE_LEGACY),
    ("wbms:custom", "v2", ENGINE_V2),
    ("wbms:0.13", "auto", ENGINE_LEGACY),
])
def test_detect_engine_from_image_tag(image: str, override: str | None, expected: str) -> None:
    assert detect_engine(image, override) == expected


def test_from_env_keeps_v2_outputs_apart_from_legacy(tmp_path: Path, monkeypatch, clean_runner) -> None:  # noqa: F811
    monkeypatch.setenv("BACKEND_WBMS_WB_DIR", str(tmp_path / "runs" / "wb"))
    monkeypatch.setenv("BACKEND_WBMS_FUSION_DIR", str(tmp_path / "fusion"))
    monkeypatch.delenv("BACKEND_WBMS_ENGINE", raising=False)
    monkeypatch.delenv("BACKEND_WBMS_IMAGE", raising=False)
    legacy = WbmsSettings.from_env()
    assert legacy.engine == ENGINE_LEGACY and not legacy.is_v2
    assert legacy.wb_output_dir == tmp_path / "runs" / "wb" and legacy.fusion_work_dir == tmp_path / "fusion"
    assert legacy.mask_root == legacy.aux_dir and legacy.mask_mount == "/aux"

    monkeypatch.setenv("BACKEND_WBMS_IMAGE", "wbms:v2")
    monkeypatch.setenv("BACKEND_WBMS_V2_REF_DIR", str(tmp_path / "ref"))
    v2 = WbmsSettings.from_env()
    assert v2.is_v2 and v2.engine == ENGINE_V2
    assert v2.wb_output_dir == tmp_path / "runs" / "wb_v2" and v2.fusion_work_dir == tmp_path / "fusion_v2"
    assert v2.model_dir == tmp_path / "ref" / "model" and v2.mask_root == tmp_path / "ref" and v2.mask_mount == "/bundle"
    assert v2.segmentation_timeout_s == 7200.0 and v2.gpu_min_free_mib == 23000
    assert len(v2.v2_ref_problems()) == 2, "빈 기준 폴더는 지형 · 모델 둘 다 없다고 알린다"


def test_cpu_runtime_env_adds_runtime_flag_only_on_cpu_runs(tmp_path: Path, monkeypatch, clean_runner) -> None:  # noqa: F811
    mounts = [(tmp_path, "/out", False)]
    monkeypatch.delenv("BACKEND_WBMS_CPU_RUNTIME", raising=False)
    assert "--runtime" not in docker_prefix("docker", "wbms:v2", mounts)
    monkeypatch.setenv("BACKEND_WBMS_CPU_RUNTIME", "runc")
    cpu = docker_prefix("docker", "wbms:v2", mounts)
    assert cpu[cpu.index("--runtime") + 1] == "runc"
    assert "--runtime" not in docker_prefix("docker", "wbms:v2", mounts, gpu=True), "GPU 실행은 nvidia 런타임이 필요하다"


# ── 카탈로그 ────────────────────────────────────────────────────────────────


def test_v2_catalog_overlay_changes_umbra_stations_and_gate_groups() -> None:
    legacy, v2 = default_catalog(), default_catalog(ENGINE_V2)
    assert legacy.module_sensor("umbra") == "iceye" and legacy.pixel_m("umbra") == 3.0
    assert legacy.testbed("busan")["stations"] == ["jeongcheon", "hupo", "gimhae", "gupo"], "옛 엔진 표는 그대로"
    assert legacy.testbed("dcd")["stations"] == ["daecheong", "jojeongji", "bangsuro"]
    assert legacy.gate_excluded("dcd") == []

    assert v2.module_sensor("umbra") == "umbra" and v2.module_name("umbra") == "Umbra" and v2.pixel_m("umbra") == 0.5
    assert v2.pixel_m("iceye") == 3.0 and v2.pixel_m("planet") == 3.0
    assert v2.sensor("umbra")["weights"] == "Umbra_AUG_AttnUnet_class_iou_max_notestsample_v3.h5"
    assert v2.stations_for("busan", "iceye") == BUSAN_STATIONS and v2.stations_for("busan", "planet") == BUSAN_STATIONS
    assert v2.stations_for("dcd", "planet") == ["daecheong", "jojeongji"]
    assert v2.stations_for("dcd", "umbra") == ["jojeongji"], "Umbra 는 조정지댐 지점만 수위를 낸다"
    assert v2.gate_group("busan", "planet") == ["iceye", "planet"], "부산은 두 위성을 한 이력으로 보정한다"
    assert v2.gate_group("dcd", "planet") == ["planet"] and v2.gate_group("dcd", "umbra") == ["umbra"]
    assert v2.gate_excluded("dcd") == ["WB_DCD_Umbra_20260925T*"]
    assert v2.testbed("busan")["mask_template"] == "03_mask/{testbed}_{image_date}_mask3_utm.tif"
    assert v2.sensor("iceye").get("lsmap") is True and not v2.sensor("planet").get("lsmap")
    caps = v2.capabilities()
    assert caps["engine"] == ENGINE_V2 and legacy.capabilities()["engine"] == ENGINE_LEGACY


def test_pre_image_pixel_rule_follows_sensor_pixel_size(tmp_path: Path) -> None:
    (tmp_path / "pre3m.tif").write_bytes(_sar_pre_with_nodata(tmp_path, "src3m.tif"))
    assert pre_image_problems(tmp_path / "pre3m.tif", "SAR") == ([], [])
    errors, notes = pre_image_problems(tmp_path / "pre3m.tif", "SAR", 0.5)
    assert errors == [] and len(notes) == 1 and "규격은 0.5 m" in notes[0], notes


# ── ② 탐지 명령 ─────────────────────────────────────────────────────────────


def test_v2_detect_command_mounts_reference_folder_and_umbra_model(tmp_path: Path) -> None:
    client, runner, settings = _app_v2(tmp_path)
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "Pre_DCD_Umbra_20260928T031027.tif").write_bytes(b"pre")
    (scene / "Pre_DCD_Umbra_20260928T031027_meta.json").write_text("{}", encoding="utf-8")
    (scene / "mask3.tif").write_bytes(b"mask")
    adapter = client.app.state.wbms_segmentation
    resolved = adapter.resolve_scene("umbra", "dcd", "20260928", str(scene / "Pre_DCD_Umbra_20260928T031027.tif"), mask_tif=str(scene / "mask3.tif"))
    argv = adapter.build_command(resolved)
    assert _arg(argv, "--sensor") == "umbra" and _arg(argv, "--weights") == "/model/Umbra_AUG_AttnUnet_class_iou_max_notestsample_v3.h5"
    assert _arg(argv, "--input") == "/scene/Pre_DCD_Umbra_20260928T031027.tif" and _arg(argv, "--mask") == "/mask3/mask3.tif"
    mounts = _mounts(argv)
    assert mounts["/bundle"] == settings.v2_ref_dir and mounts["/model"] == settings.v2_ref_dir / "model"
    assert mounts["/out"] == settings.wb_output_dir and "/aux" not in mounts
    assert "wbms:v2" in argv and runner.calls == []

    busan = adapter.resolve_scene("iceye", "busan", "20200416")
    assert busan["mask_container"] == "/bundle/03_mask/busan_20200416_mask3_utm.tif", "부산 마스크는 기준 폴더의 03_mask 에서 읽는다"
    (settings.v2_ref_dir / "model" / "WBMS_SAR_ICEYE.h5").unlink()
    with pytest.raises(WbmsInputError, match="wbms_v2_setup"):
        adapter.resolve_scene("iceye", "busan", "20200416")


# ── ④ 게이트 어댑터 ─────────────────────────────────────────────────────────


def test_gate_history_keeps_only_complete_maps_of_the_sensor_group(tmp_path: Path) -> None:
    gate, _runner, settings = _gate(tmp_path)
    seed_wb(settings, "WB_Busan_ICEYE_20200416T183630")
    seed_wb(settings, "WB_Busan_PlanetScope_20200325T021316")
    seed_wb(settings, "WB_Busan_ICEYE_20200415T183220", status="FAILED")
    seed_wb(settings, "WB_Busan_ICEYE_20200302T183857", folder="_staging/x")
    seed_wb(settings, "WB_Busan_ICEYE_20200330T190048", folder="_superseded/run1")
    seed_wb(settings, "WB_DCD_PlanetScope_20260927T025703")
    seed_wb(settings, "WB_DCD_Umbra_20260928T031027")
    seed_wb(settings, "WB_DCD_Umbra_20260925T030356")  # 면적만 쓰는 장면
    assert sorted(gate.history("busan", "iceye")) == [("ICEYE", "20200416T183630"), ("PlanetScope", "20200325T021316")]
    assert sorted(gate.history("busan", "planet")) == sorted(gate.history("busan", "iceye")), "부산은 어느 위성으로 불러도 같은 묶음"
    assert list(gate.history("dcd", "planet")) == [("PlanetScope", "20260927T025703")]
    assert list(gate.history("dcd", "umbra")) == [("Umbra", "20260928T031027")], "면적 전용 장면과 다른 위성은 빠진다"


def test_gate_run_mounts_each_map_read_only_and_reads_station_outputs(tmp_path: Path) -> None:
    gate, runner, settings = _gate(tmp_path)
    seed_wb(settings, "WB_Busan_ICEYE_20200416T183630")
    seed_wb(settings, "WB_Busan_PlanetScope_20200325T021316")
    upload = tmp_path / "upload_mask.tif"
    upload.write_bytes(b"wb")
    outcome = gate.run("busan", "planet", current={"WB_Busan_PlanetScope_20200414T021413.tif": upload})

    argv = runner.calls[0]
    assert "/WBMS/wbms_modules/Correct.py" in argv and "--force" in argv
    assert _arg(argv, "--testbed") == "busan" and _arg(argv, "--wb_dir") == "/wb" and _arg(argv, "--output_dir") == "/out"
    assert _arg(argv, "--loc_id") == ",".join(BUSAN_STATIONS)
    volumes = [value for flag, value in zip(argv, argv[1:]) if flag == "-v"]
    wb_volumes = [v for v in volumes if ":/wb/" in v]
    assert len(wb_volumes) == 3 and all(v.endswith(".tif:ro") for v in wb_volumes), wb_volumes
    assert f"{upload}:/wb/WB_Busan_PlanetScope_20200414T021413.tif:ro" in volumes, "업로드 지도는 규약 이름으로 얹는다"
    assert f"{settings.v2_ref_dir}:/bundle:ro" in volumes
    assert _mounts(argv)["/out"] == settings.fusion_work_dir / "gate" / "busan" / "iceye-planet"

    assert outcome["returncode"] == 0 and outcome["run_id"] == runner.gate_run_id and outcome["group"] == ["iceye", "planet"]
    assert outcome["scenes"] == ["WB_Busan_PlanetScope_20200325T021316.tif", "WB_Busan_PlanetScope_20200414T021413.tif",
                                 "WB_Busan_ICEYE_20200416T183630.tif"], "촬영 시각 순"
    assert set(outcome["stations"]) == set(BUSAN_STATIONS)
    hupo = outcome["stations"]["hupo"]
    assert hupo["status"] == "COMPLETE" and len(hupo["records"]) == 3 and hupo["doc"]["validation_status"] == "validated_13st_reduced"


def test_gate_partial_failure_stale_output_and_global_failure(tmp_path: Path) -> None:
    gate, runner, settings = _gate(tmp_path)
    seed_wb(settings, "WB_Busan_ICEYE_20200416T183630")
    runner.gate_failures = {"yangsan": "GAUGE_FETCH_FAILED"}
    outcome = gate.run("busan", "iceye")
    assert outcome["returncode"] == 2, "지점 일부 실패(종료 2)는 결과로 돌려준다"
    assert outcome["stations"]["yangsan"]["status"] == "FAILED" and outcome["stations"]["yangsan"]["reason"] == "GAUGE_FETCH_FAILED"
    assert outcome["stations"]["hupo"]["status"] == "COMPLETE"

    runner.gate_failures = {}
    runner.gate_marker_run_id = "20200101T000000Z_old"  # 이번 실행이 쓴 산출이 아닌 꼴
    stale = gate.run("busan", "iceye")
    assert stale["stations"]["hupo"]["status"] == GATE_STATUS_MISSING and stale["stations"]["hupo"]["reason"] == "STALE_OUTPUT"
    assert stale["stations"]["hupo"]["records"] == []

    runner.gate_returncode = 1
    with pytest.raises(WbmsExecutionError, match="게이트"):
        gate.run("busan", "iceye")


def test_gate_refuses_bad_inputs_and_legacy_engine(tmp_path: Path) -> None:
    gate, runner, settings = _gate(tmp_path)
    with pytest.raises(WbmsInputError, match="수체 지도가 없음"):
        gate.run("busan", "iceye")
    seed_wb(settings, "WB_Busan_ICEYE_20200416T183630")
    with pytest.raises(WbmsInputError, match="규약"):
        gate.run("busan", "iceye", current={"WB_DCD_PlanetScope_20260927T025703.tif": tmp_path / "x.tif"})
    with pytest.raises(WbmsInputError, match="unknown testbed"):
        gate.run("nowhere", "iceye")
    assert runner.calls == []
    legacy = WbmsGateAdapter(make_wbms_settings(tmp_path / "legacy"), runner)
    assert legacy.available is False
    with pytest.raises(WbmsInputError, match="v2"):
        legacy.run("busan", "iceye")


# ── 보정값을 우리 기록으로 ──────────────────────────────────────────────────


def test_apply_gate_correction_converts_el_to_staff_gauge_reading() -> None:
    item = {"loc_id": "hupo", "water_level_m": 1.52, "corrected_water_level_m": None}
    hit = {"corrected_water_level_m": 0.798, "gdt_used": -0.985, "water_level_m": 1.52, "trust": 0.995, "scene_key": "PlanetScope_20200218T020429Z"}
    assert apply_gate_correction(item, hit, run_id="r1", validation_status="validated_13st_reduced") is True
    assert item["corrected_water_level_m"] == pytest.approx(1.783), "수위표 읽음값 = EL − 영점 표고"
    assert item["corrected_basis"] == "staff_gauge" and item["correction_mode"] == "gate"
    assert item["offset_m"] == pytest.approx(1.783 - 1.52)
    assert item["gate"]["corrected_el_m"] == pytest.approx(0.798) and item["gate"]["gdt_used"] == pytest.approx(-0.985)
    assert item["gate"]["run_id"] == "r1" and item["gate"]["validation_status"] == "validated_13st_reduced"

    dam = {"loc_id": "daecheong", "water_level_m": 75.1}
    assert apply_gate_correction(dam, {"corrected_water_level_m": 76.42, "gdt_used": None}) is True
    assert dam["corrected_water_level_m"] == pytest.approx(76.42) and dam["corrected_basis"] == "elevation", "댐은 이미 EL"

    untouched = {"loc_id": "x", "water_level_m": 1.0, "corrected_water_level_m": None}
    assert apply_gate_correction(untouched, {"corrected_water_level_m": float("nan")}) is False
    assert apply_gate_correction(untouched, {"corrected_water_level_m": None}) is False
    assert untouched == {"loc_id": "x", "water_level_m": 1.0, "corrected_water_level_m": None}


def test_correction_is_not_inherited_across_engine_generations() -> None:
    old = {"water_level_m": 0.42, "corrected_water_level_m": 1.79, "offset_m": 1.37, "correction_mode": "fusion-lstm"}
    same = {"water_level_m": 0.42, "corrected_water_level_m": None}
    assert inherit_level_correction(dict(same), old) is True, "같은 세대 · 같은 원 수위면 물려받는다"
    fresh = {"water_level_m": 0.42, "corrected_water_level_m": None, "engine": "v2"}
    assert inherit_level_correction(fresh, old) is False and fresh["corrected_water_level_m"] is None


# ── 파이프라인: ③ v2 → ④ 게이트 ────────────────────────────────────────────


def test_pipeline_v2_levels_use_window_area_and_gate_correction(tmp_path: Path) -> None:
    client, runner, settings = _app_v2(tmp_path)
    seed_wb(settings, "WB_Busan_ICEYE_20200416T183630")  # 이력 한 장
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": REGION_ID, "sensor": "planet", "image_date": "2020-03-25"},
        files={
            "pre_file": ("pre.tif", _geotiff_bytes(tmp_path, "pre_a.tif"), "image/tiff"),
            "mask_file": ("mask.tif", _geotiff_bytes(tmp_path, "mask_a.tif", mask=True), "image/tiff"),
        },
    )
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200325_PlanetScope")
    assert payload["status"] == "done", payload
    steps = _steps(payload)
    assert steps["levels"]["status"] == "done", steps["levels"]
    assert "④ 게이트 보정 5/5지점(장면 2장 이력)" in steps["levels"]["detail"], steps["levels"]["detail"]

    wlwa = [c for c in runner.calls if "/WBMS/wbms_modules/calc_wlwa.py" in c]
    assert [_arg(c, "--loc_id") for c in wlwa] == BUSAN_STATIONS
    for argv in wlwa:
        assert "--dem" not in argv and "--force" in argv and "--lsmap" not in argv, "광학은 가림 지도 인자를 주지 않는다"
        mounts = _mounts(argv)
        assert mounts["/bundle"] == settings.v2_ref_dir and "/aux" not in mounts
        assert mounts["/out"] == settings.fusion_work_dir / "wlwa" / "planet" / _arg(argv, "--loc_id")
    gate_calls = [c for c in runner.calls if "/WBMS/wbms_modules/Correct.py" in c]
    assert len(gate_calls) == 1
    wb_names = sorted(c.rsplit("/", 1)[1] for c in _mounts(gate_calls[0]) if c.startswith("/wb/"))
    assert wb_names == ["WB_Busan_ICEYE_20200416T183630.tif", "WB_Busan_PlanetScope_20200325T000000.tif"]

    doc = _levels(tmp_path, REGION_ID)
    assert "note_v2_ko" in doc
    fresh = [r for r in doc["records"] if r["date"] == "2020-03-25"]
    assert sorted(r["loc_id"] for r in fresh) == sorted(BUSAN_STATIONS)
    for item in fresh:
        assert item["engine"] == "v2" and item["water_level_m"] == pytest.approx(0.42)
        assert item["water_area_km2"] == pytest.approx(WINDOW_PIXELS * 9 / 1e6), "지점 창 면적 = 창 안 물 화소 수 × 화소 넓이"
        assert item["area_scope"] == "window" and item["window_water_pixels"] == WINDOW_PIXELS
        assert item["scene_water_area_km2"] == pytest.approx(51.35) and item["scene_valid_area_km2"] == pytest.approx(400.0)
        assert item["correction_mode"] == "gate" and item["corrected_basis"] == "staff_gauge"
        assert item["corrected_water_level_m"] == pytest.approx(GATE_EL_M - BUSAN_GDT_M)
        assert item["gate"]["scene_key"] == "PlanetScope_20200325T000000Z" and item["gate"]["run_id"] == runner.gate_run_id
    assert any(r["date"] == "2023-06-01" and r["loc_id"] == "gupo" for r in doc["records"]), "기존 기록은 그대로"

    served = client.get(f"/api/v1/regions/{REGION_ID}/satellite/levels", params={"start": "2020-03-25", "end": "2020-03-25"}).json()
    assert served["n"] == 5 and "게이트 보정" in served["note_ko"]
    old = client.get(f"/api/v1/regions/{REGION_ID}/satellite/levels", params={"start": "2023-06-01", "end": "2023-06-01"}).json()
    assert old["n"] >= 1 and "게이트 보정" not in old["note_ko"], "옛 기록만 있는 응답의 안내는 그대로"


def test_pipeline_v2_keeps_raw_levels_when_gate_fails(tmp_path: Path) -> None:
    client, runner, _settings = _app_v2(tmp_path)
    runner.gate_failures = {"yangsan": "GAUGE_FETCH_FAILED"}
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": REGION_ID, "sensor": "planet", "image_date": "2020-03-25"},
        files={
            "pre_file": ("pre.tif", _geotiff_bytes(tmp_path, "pre_b.tif"), "image/tiff"),
            "mask_file": ("mask.tif", _geotiff_bytes(tmp_path, "mask_b.tif", mask=True), "image/tiff"),
        },
    )
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200325_PlanetScope")
    assert payload["status"] == "done", payload
    assert "④ 게이트 보정 4/5지점" in _steps(payload)["levels"]["detail"]
    assert any("yangsan: GAUGE_FETCH_FAILED" in w for w in payload["warnings"]), payload["warnings"]
    by_loc = {r["loc_id"]: r for r in _levels(tmp_path, REGION_ID)["records"] if r["date"] == "2020-03-25"}
    assert by_loc["yangsan"]["corrected_water_level_m"] is None and by_loc["yangsan"]["correction_mode"] == "none"
    assert by_loc["yangsan"]["water_level_m"] == pytest.approx(0.42), "③ 판독 수위는 남는다"
    assert by_loc["hupo"]["correction_mode"] == "gate"

    # 실행 전체가 실패해도 수위 단계는 끝나고 경고만 남는다
    runner.gate_failures = {}
    runner.gate_returncode = 1
    again = client.post(
        "/api/v1/scenes",
        data={"region_id": REGION_ID, "sensor": "planet", "image_date": "2020-04-14"},
        files={
            "pre_file": ("pre.tif", _geotiff_bytes(tmp_path, "pre_c.tif"), "image/tiff"),
            "mask_file": ("mask.tif", _geotiff_bytes(tmp_path, "mask_c.tif", mask=True), "image/tiff"),
        },
    )
    assert again.status_code == 202, again.text
    payload = _wait(client, "20200414_PlanetScope")
    assert payload["status"] == "done" and _steps(payload)["levels"]["status"] == "done", payload
    assert any("④ 게이트 보정을 돌리지 못해" in w for w in payload["warnings"]), payload["warnings"]
    later = [r for r in _levels(tmp_path, REGION_ID)["records"] if r["date"] == "2020-04-14"]
    assert len(later) == 5 and all(r["corrected_water_level_m"] is None and r["engine"] == "v2" for r in later)


def test_pipeline_v2_iceye_layover_map_is_mounted_when_next_to_the_scene(tmp_path: Path, monkeypatch) -> None:
    client, runner, settings = _app_v2(tmp_path)
    runner.acq_stamp = "183630"
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    pre = incoming / "Pre_Busan_ICEYE_20200416T183630.tif"
    pre.write_bytes(_sar_pre_with_nodata(tmp_path, "iceye_src.tif"))
    monkeypatch.setenv("SCENE_PATH_ROOTS", str(incoming))

    def submit(day: str) -> dict:
        response = client.post(
            "/api/v1/scenes",
            data={"region_id": REGION_ID, "sensor": "iceye", "image_date": day, "acquisition_time": "183630", "pre_path": str(pre)},
        )
        assert response.status_code == 202, response.text
        payload = _wait(client, f"{day.replace('-', '')}_ICEYE")
        assert payload["status"] == "done", payload
        return payload

    # (1) 가림 지도가 없으면 빼지 않고 읽고 경고를 남긴다
    payload = submit("2020-04-16")
    wlwa = [c for c in runner.calls if "/WBMS/wbms_modules/calc_wlwa.py" in c]
    assert wlwa and all(_arg(c, "--lsmap") == "off" and "--lsmap_dir" not in c for c in wlwa)
    assert LSMAP_MISSING_WARNING in payload["warnings"]

    # (2) 사진 옆에 <이름>_lsmap.tif 가 있으면 그 파일을 /lsmap 에 붙이고 켠다
    (incoming / "Pre_Busan_ICEYE_20200416T183630_lsmap.tif").write_bytes(b"lsmap")
    runner.calls.clear()
    payload = submit("2020-04-16")
    wlwa = [c for c in runner.calls if "/WBMS/wbms_modules/calc_wlwa.py" in c]
    assert wlwa and all(_arg(c, "--lsmap") == "on" and _arg(c, "--lsmap_dir") == "/lsmap" for c in wlwa)
    volumes = [value for flag, value in zip(wlwa[0], wlwa[0][1:]) if flag == "-v"]
    assert f"{incoming / 'Pre_Busan_ICEYE_20200416T183630_lsmap.tif'}:/lsmap/Pre_Busan_ICEYE_20200416T183630_lsmap.tif:ro" in volumes
    assert LSMAP_MISSING_WARNING not in payload["warnings"]
    detect = next(c for c in runner.calls if "/WBMS/wbms_modules/detect_water.py" in c)
    assert _arg(detect, "--mask") == "/bundle/03_mask/busan_20200416_mask3_utm.tif"


def test_pipeline_v2_area_only_scene_skips_levels(tmp_path: Path) -> None:
    client, runner, _settings = _app_v2(tmp_path)
    runner.acq_stamp = "030356"
    pre = _sar_pre_with_nodata(tmp_path, "umbra_3m.tif")
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": DCD_REGION_ID, "sensor": "UMBRA", "image_date": "2026-09-25", "acquisition_time": "030356"},
        files={"pre_file": ("umbra.tif", pre, "image/tiff"),
               "mask_file": ("mask.tif", _geotiff_bytes(tmp_path, "mask_u.tif", mask=True), "image/tiff")},
    )
    assert response.status_code == 202, response.text
    payload = _wait(client, "20260925_Umbra")
    assert payload["status"] == "done", payload
    levels = _steps(payload)["levels"]
    assert levels["status"] == "skipped" and AREA_ONLY_SCENE_NOTE in levels["detail"], levels
    assert not any("/WBMS/wbms_modules/calc_wlwa.py" in c or "/WBMS/wbms_modules/Correct.py" in c for c in runner.calls)
    assert _steps(payload)["area"]["status"] == "done", "면적은 그대로 낸다"


# ── 상태 · 옛 ④ 끝점 ────────────────────────────────────────────────────────


def test_status_reports_engine_and_legacy_fusion_endpoint_is_closed_under_v2(tmp_path: Path) -> None:
    client, _runner, settings = _app_v2(tmp_path)
    status = client.get("/api/v1/wbms/status").json()
    assert status["engine"] == "v2" and status["level_correction"] == "gate"
    assert status["v2_ref_available"] is True and status["v2_ref_problems"] == [] and status["v2_ref_dir"] == str(settings.v2_ref_dir)
    refused = client.post("/api/v1/wbms/fusion/corrections", json={
        "loc_id": "gupo", "observations": [{"date": "20200416", "satellite": "iceye", "water_level_m": 0.6}],
    })
    assert refused.status_code == 409, refused.text

    legacy_app = create_app(Settings(result_dir=tmp_path / "legacy_results"), make_wbms_settings(tmp_path / "legacy"))
    legacy = TestClient(legacy_app).get("/api/v1/wbms/status").json()
    assert legacy["engine"] == "legacy" and legacy["level_correction"] == "fusion-lstm" and legacy["v2_ref_available"] is None


# ── 기준 폴더 · 이력 준비 도구 ──────────────────────────────────────────────

SETUP_TOOL = Path(__file__).resolve().parents[2] / "scripts" / "wbms_v2_setup.py"


@pytest.fixture()
def setup_tool():
    import importlib.util

    spec = importlib.util.spec_from_file_location("watercast_wbms_v2_setup_tool", SETUP_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toy_bundles(root: Path) -> Path:
    """전달 묶음 꼴의 아주 작은 대역 — 부산(모델·지형·마스크·지도 2장) + 대청(모델·Umbra 모델·지형·지도 2장)."""

    import hashlib

    def put(bundle: Path, rel: str, data: bytes) -> None:
        path = bundle / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def wb(bundle: Path, sub: str, name: str, status: str = "COMPLETE") -> None:
        date = name.rsplit("_", 1)[1][:8]
        put(bundle, f"{sub}/{date[:4]}/{date}/{name}.tif", b"wb-" + name.encode())
        put(bundle, f"{sub}/{date[:4]}/{date}/{name}_meta.json", b"{}")
        put(bundle, f"{sub}/{date[:4]}/{date}/{name}_qc.json", json.dumps({"base": name, "status": status}).encode())

    busan, dcd = root / "BUSAN_bundle_v023_r1", root / "DCD_bundle_v024_r2"
    put(busan, "02_model/WBMS_SAR_ICEYE.h5", b"iceye-weights")
    put(busan, "02_model/model_def.py", b"# model")
    put(busan, "02_model/notes.txt", b"not a model file")
    put(busan, "03_dem/ngii_busan_32652_3m_topofilled.tif", b"busan-dem")
    put(busan, "03_mask/busan_20200416_mask3_utm.tif", b"mask3")
    wb(busan, "10_wb", "WB_Busan_ICEYE_20200416T183630")
    wb(busan, "10_wb", "WB_Busan_ICEYE_20200415T183220", status="FAILED")
    wb(busan, "14_gate_test/wb_busan", "WB_Busan_ICEYE_20200302T183857")  # 시험용 사본 자리는 읽지 않는다
    put(dcd, "02_model/WBMS_SAR_ICEYE.h5", b"iceye-weights")  # 두 묶음에 같은 파일
    put(dcd, "02_model_umbra/Umbra_AUG_AttnUnet_class_iou_max_notestsample_v3.h5", b"umbra-weights")
    put(dcd, "03_dem/dcd_dem_3m.tif", b"dcd-dem")
    put(dcd, "01_l1_pre_umbra05/20260928/dcd_20260928_umbra05_mask3_utm.tif", b"umbra-mask")  # Umbra 마스크는 옮기지 않는다
    wb(dcd, "10_wb/PlanetScope", "WB_DCD_PlanetScope_20260927T025703")
    wb(dcd, "10_wb_umbra05_0925", "WB_DCD_Umbra_20260925T030356")
    for bundle in (busan, dcd):
        lines = [f"{hashlib.md5(p.read_bytes()).hexdigest()}  ./{p.relative_to(bundle).as_posix()}"
                 for p in sorted(bundle.rglob("*")) if p.is_file() and p.suffix in (".h5", ".tif")]
        (bundle / "checksums.md5").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_setup_tool_builds_reference_folder_and_history(tmp_path: Path, setup_tool, capsys) -> None:
    bundles = _toy_bundles(tmp_path / "bundles")
    ref, wb_dir = tmp_path / "ref", tmp_path / "wb_v2"
    args = ["--bundles", str(bundles), "--ref-dir", str(ref), "--wb-dir", str(wb_dir)]

    assert setup_tool.main([*args, "--check"]) == 0
    assert not ref.exists() and not wb_dir.exists(), "--check 는 아무것도 쓰지 않는다"

    assert setup_tool.main(args) == 0
    out = capsys.readouterr().out
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == [
        "03_dem/dcd_dem_3m.tif", "03_dem/ngii_busan_32652_3m_topofilled.tif", "03_mask/busan_20200416_mask3_utm.tif",
        "model/Umbra_AUG_AttnUnet_class_iou_max_notestsample_v3.h5", "model/WBMS_SAR_ICEYE.h5", "model/model_def.py",
    ]
    assert sorted(p.name for p in wb_dir.rglob("WB_*.tif")) == [
        "WB_Busan_ICEYE_20200416T183630.tif", "WB_DCD_PlanetScope_20260927T025703.tif", "WB_DCD_Umbra_20260925T030356.tif",
    ], "완료 표지가 붙은 지도만, 정해 둔 자리에서만"
    assert (wb_dir / "2020" / "20200416" / "WB_Busan_ICEYE_20200416T183630_qc.json").is_file()
    assert "장면 3장" in out and "BACKEND_WBMS_IMAGE=wbms:v2" in out

    # 수체 지도는 복사본이다(엔진이 다시 써도 전달 원본은 그대로) · 다시 돌려도 덮지 않는다
    placed = wb_dir / "2020" / "20200416" / "WB_Busan_ICEYE_20200416T183630.tif"
    source = bundles / "BUSAN_bundle_v023_r1" / "10_wb" / "2020" / "20200416" / "WB_Busan_ICEYE_20200416T183630.tif"
    assert placed.stat().st_ino != source.stat().st_ino
    placed.write_bytes(b"rerun by the engine")
    assert setup_tool.main(args) == 0
    assert placed.read_bytes() == b"rerun by the engine"
    assert setup_tool.main([*args, "--force"]) == 0
    assert placed.read_bytes() == source.read_bytes()

    # 만든 기준 폴더는 엔진 설정이 그대로 받아들인다(모델 · 지형이 다 있음)
    settings = dataclasses.replace(make_v2_settings(tmp_path / "s"), v2_ref_dir=ref)
    assert settings.v2_ref_problems() == []


def test_setup_tool_stops_on_checksum_mismatch_and_missing_bundles(tmp_path: Path, setup_tool, capsys) -> None:
    bundles = _toy_bundles(tmp_path / "bundles")
    (bundles / "DCD_bundle_v024_r2" / "03_dem" / "dcd_dem_3m.tif").write_bytes(b"corrupted")
    ref, wb_dir = tmp_path / "ref", tmp_path / "wb_v2"
    args = ["--bundles", str(bundles), "--ref-dir", str(ref), "--wb-dir", str(wb_dir)]
    assert setup_tool.main(args) == 1
    assert "dcd_dem_3m.tif" in capsys.readouterr().err
    assert not ref.exists() and not wb_dir.exists(), "체크섬이 틀리면 아무것도 놓지 않는다"
    assert setup_tool.main([*args, "--no-verify", "--no-history"]) == 0
    assert (ref / "03_dem" / "dcd_dem_3m.tif").is_file() and not wb_dir.exists()

    empty = tmp_path / "empty"
    empty.mkdir()
    assert setup_tool.main(["--bundles", str(empty), "--ref-dir", str(tmp_path / "r2")]) == 2


def test_new_map_folder_is_opened_for_the_engine_user(tmp_path):
    """새로 만든 수체 지도 폴더는 다른 uid 의 탐지 컨테이너가 쓸 수 있어야 하고, 있던 폴더 권한은 그대로다."""
    from backend.app.adapters.wbms_segmentation import _open_new_dir

    kept = tmp_path / "wbms_runs"
    kept.mkdir(mode=0o755)
    kept.chmod(0o755)
    made = _open_new_dir(kept / "wb_v2" / "2026")
    assert made.is_dir()
    assert (kept / "wb_v2").stat().st_mode & 0o777 == 0o777
    assert made.stat().st_mode & 0o777 == 0o777
    assert kept.stat().st_mode & 0o777 == 0o755
    _open_new_dir(kept)
    assert kept.stat().st_mode & 0o777 == 0o755


# ── ① 전처리 설명 파일: v2 의 ② 가 요구하는 칸 ──────────────────────────────────────────────


def _v2_required_meta_gaps(meta: dict) -> list[str]:
    """v2 모듈의 필수 칸 검사(wbms_common.assert_meta_complete)와 같은 규칙으로 빈칸을 센다."""
    entry = meta.get("Entry") or {}
    values = {
        "OrbitNumber": meta.get("OrbitNumber"), "OrbitDirection": meta.get("OrbitDirection"), "ImageDate": meta.get("ImageDate"),
        "Scene_UL.x": (entry.get("Scene_UL") or {}).get("x"), "Scene_UL.y": (entry.get("Scene_UL") or {}).get("y"),
        "Scene_Posting.x": (entry.get("Scene_Posting") or {}).get("x"), "Scene_Posting.y": (entry.get("Scene_Posting") or {}).get("y"),
    }
    return [key for key, value in values.items() if value is None or str(value).strip() in ("", "None")]


def test_fill_pre_meta_fills_only_empty_fields_from_the_photo_grid(tmp_path: Path) -> None:
    import rasterio

    from backend.app.pipeline.steps import fill_pre_meta

    photo = tmp_path / "pre.tif"
    photo.write_bytes(_geotiff_bytes(tmp_path, "pre_meta_src.tif"))
    with rasterio.open(photo) as src:
        transform = src.transform
    meta = {"ImageDate": "20260927", "Entry": {"date": "20260927"}}
    assert fill_pre_meta(meta, photo) == ["OrbitNumber", "OrbitDirection", "Scene_UL", "Scene_Posting"]
    assert _v2_required_meta_gaps(meta) == []
    assert meta["OrbitNumber"] == "NA" and not meta["OrbitDirection"].startswith("NA"), "Umbra 는 방향 칸의 NA 를 빈칸으로 센다"
    assert float(meta["Entry"]["Scene_UL"]["x"]) == transform.c and float(meta["Entry"]["Scene_UL"]["y"]) == transform.f
    assert float(meta["Entry"]["Scene_Posting"]["x"]) == abs(transform.a)
    assert float(meta["Entry"]["Scene_Posting"]["y"]) == abs(transform.e)

    delivered = {
        "OrbitNumber": "9034266", "OrbitDirection": "DESCENDING", "ImageDate": "20260927",
        "Entry": {"Scene_UL": {"x": "357867.0", "y": "4043247.0"}, "Scene_Posting": {"x": "3.0", "y": "3.0"}},
    }
    kept = json.loads(json.dumps(delivered))
    assert fill_pre_meta(kept, photo) == [] and kept == delivered, "값이 있는 설명 파일은 그대로 둔다"


def test_pipeline_v2_uploaded_photo_gets_the_meta_fields_the_engine_requires(tmp_path: Path) -> None:
    """사진만 올린 장면(설명 파일 없음)도 v2 탐지가 돌 수 있어야 한다 — 실물 모듈은 이 칸이 비면 실패로 끝낸다."""
    client, runner, _settings = _app_v2(tmp_path)
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": REGION_ID, "sensor": "iceye", "image_date": "2020-04-16"},
        files={"pre_file": ("pre.tif", _geotiff_bytes(tmp_path, "pre_only.tif"), "image/tiff")},
    )
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200416_ICEYE")
    assert _steps(payload)["detect"]["status"] == "done", payload
    assert len(runner.detect_pre_meta) == 1
    assert _v2_required_meta_gaps(runner.detect_pre_meta[0]) == []


def test_pipeline_v2_completes_a_sidecar_left_by_the_old_engine(tmp_path: Path) -> None:
    """옛 판으로 받은 장면을 v2 로 다시 넣으면 남아 있던 설명 파일(궤도·격자 칸 없음)을 채워서 쓴다."""
    client, runner, settings = _app_v2(tmp_path)
    work = tmp_path / "user" / REGION_ID / "uploads" / "20200416_ICEYE"
    work.mkdir(parents=True)
    old = {"Document": "PreprocessedImage", "ImageDate": "20200416", "Entry": {"date": "20200416", "AcquisitionDateTime": "2020-04-16T00:00:00Z"}}
    (work / "Pre_Busan_ICEYE_20200416T000000_meta.json").write_text(json.dumps(old), encoding="utf-8")
    response = client.post(
        "/api/v1/scenes",
        data={"region_id": REGION_ID, "sensor": "iceye", "image_date": "2020-04-16"},
        files={"pre_file": ("pre.tif", _geotiff_bytes(tmp_path, "pre_again.tif"), "image/tiff")},
    )
    assert response.status_code == 202, response.text
    payload = _wait(client, "20200416_ICEYE")
    assert _steps(payload)["detect"]["status"] == "done", payload
    seen = runner.detect_pre_meta[0]
    assert _v2_required_meta_gaps(seen) == []
    assert seen["Entry"]["AcquisitionDateTime"] == "2020-04-16T00:00:00Z", "있던 값은 그대로"
