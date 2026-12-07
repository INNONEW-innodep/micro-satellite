"""장면 파이프라인 잡 저장소 — 장면당 백그라운드 스레드 1개, 상태는 장면 폴더의 status.json.

``backend/app/gauge/jobs.py`` 의 ``GaugeTrainJobs`` 와 같은 꼴(ThreadPoolExecutor + 잠금)이되,
상태를 메모리에만 두지 않고 ``<backend/data>/scenes/<region_id>/<scene_id>/status.json`` 에
변경 때마다 적는다 — GET 이 언제든 답하고 서버를 재시작해도 기록이 남는다. 재시작 시
아직 ``queued``/``running`` 이던 기록은 ``failed`` ("서버 재시작으로 중단") 로 바꾼다.

같은 scene_id(``<yyyymmdd>_<센서>``)의 파이프라인은 한 번에 하나만 돈다(409).
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..wbms.liaison import LIAISON_KEYS
from .steps import (
    LEVEL_FORECAST_WRITER,
    STEP_LABELS,
    STEP_ORDER,
    PipelineServices,
    ScenePipelineRunner,
    iso_date,
    prediction_detail,
    prediction_history_entry,
    utc_now_iso,
    write_json,
)

ACTIVE_STATUSES = frozenset({"queued", "running"})
RESTART_ERROR = "서버 재시작으로 중단"
OUTPUT_KEYS: tuple[str, ...] = (
    "quicklook_url", "overlay_url", "mask_url", "product_url", "product_name", "water_area_km2",
    "area_series_url", "levels_url", "prediction_id", "prediction_url", "folder",
)


LEVEL_FORECAST_FILE = "level_forecast.json"
# 전망 창(촬영일 + 예측일수)이 끝난 뒤에도 이만큼은 관측값이 고쳐질 수 있다고 본다(WAMIS 는 최근 며칠 값을 나중에 바로잡는다)
LEVEL_FORECAST_REVISION_MARGIN_DAYS = 7
LEVEL_FORECAST_REASONS_KO: dict[str, str] = {
    "missing": "파일이 없음(이 기능 이전에 납품한 장면)",
    "old_writer": "옛 규칙으로 만든 파일(생성 시각·입력 요약 없음)",
    "links_changed": "위성 구역과 연결된 지점 구성이 바뀜",
    "retry_failed": "지난번에 실패한 지점의 자료·모델이 바뀜",
    "model_changed": "학습 산출물이 바뀜",
    "datum_changed": "기준면 보정이 바뀜",
    "new_observations": "수위 자료가 더 들어옴(출발일 또는 전망 구간의 관측값이 달라짐)",
    "new_weather": "기상 자료가 더 들어옴",
    "forced": "전체 다시 만들기(mode=all)",
}


def _parse_day(value: Any) -> Date | None:
    try:
        return Date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def level_forecast_refresh_reason(
    doc: Mapping[str, Any] | None,
    *,
    links: Mapping[str, Any],
    inputs_now: Mapping[str, Mapping[str, Any]],
    image_date: Any,
) -> str | None:
    """장면의 ``level_forecast.json`` 을 다시 만들어야 하는 사유 코드 — 그대로 둬도 되면 ``None``.

    매일 자료를 갱신해도 장면 전부를 다시 계산하지 않도록, 파일에 적어 둔 지점별 입력 요약(``inputs``)과 지금 값을 견준다.
    수위·기상 자료가 늘어난 것은 **옛 자료 끝이 전망 창(촬영일 + 예측일수 + 여유) 안이었을 때만** 사유가 된다 — 창이
    이미 다 관측된 옛 장면은 출발일도 관측 대조값도 달라지지 않는다. 모델·기준면이 바뀌면 언제나 다시 만든다.
    """

    if doc is None:
        return "missing"
    if not doc.get("generated_at") or doc.get("writer") != LEVEL_FORECAST_WRITER:
        return "old_writer"
    entries = {str(e.get("station_id")): e for e in doc.get("stations") or [] if isinstance(e, Mapping)}
    if set(entries) != {str(k) for k in links}:
        return "links_changed"
    origin = _parse_day(image_date)
    for station_id, entry in entries.items():
        now = dict(inputs_now.get(station_id) or {})
        was = dict(entry.get("inputs") or {})
        if entry.get("status") != "ok":
            if now != was:  # 같은 입력으로는 다시 해도 같은 실패 — 매일 헛돌지 않는다
                return "retry_failed"
            continue
        if now.get("model_stamp") != was.get("model_stamp"):
            return "model_changed"
        if now.get("datum_shifts") != was.get("datum_shifts"):
            return "datum_changed"
        try:
            horizon = int(entry.get("horizon") or 30)
        except (TypeError, ValueError):
            horizon = 30
        window_end = origin + timedelta(days=horizon + LEVEL_FORECAST_REVISION_MARGIN_DAYS) if origin else None
        for key, reason in (("data_end", "new_observations"), ("weather_last_observed", "new_weather")):
            if now.get(key) == was.get(key):
                continue
            old = _parse_day(was.get(key))
            if old is None or window_end is None or old < window_end:
                return reason
    return None


class SceneConflictError(RuntimeError):
    """같은 장면의 파이프라인이 아직 돌고 있다."""


def new_pipeline_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"pl_{stamp}_{uuid.uuid4().hex[:8]}"


def _created_now_iso() -> str:
    """접수 시각 — 같은 초 안에 여러 장면이 들어와도 최신순이 흔들리지 않게 밀리초까지 적는다."""

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _newest_first(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """created_at 내림차순. 같은 시각이면 나중에 들어온 것이 앞 — 안정 정렬을 오름차순으로 한 뒤 뒤집는다."""

    return sorted(items, key=lambda item: str(item.get("created_at") or ""))[::-1]


def _empty_steps() -> list[dict[str, Any]]:
    return [
        {"key": key, "label": STEP_LABELS[key], "status": "pending", "started_at": None,
         "finished_at": None, "elapsed_s": None, "detail": None}
        for key in STEP_ORDER
    ]


def _progress(record: dict[str, Any]) -> float:
    if record.get("status") in ("done", "failed"):
        return 1.0
    steps = record.get("steps") or []
    if not steps:
        return 0.0
    terminal = sum(1 for s in steps if s.get("status") in ("done", "skipped", "failed"))
    return round(terminal / len(steps), 3)


def public_view(record: dict[str, Any]) -> dict[str, Any]:
    """API 응답 형태 — 내부 경로(internal)는 빼고 progress 를 계산해 붙인다."""

    out = {k: copy.deepcopy(v) for k, v in record.items() if k != "internal"}
    out["progress"] = _progress(record)
    outputs = {key: None for key in OUTPUT_KEYS}
    outputs.update(out.get("outputs") or {})
    out["outputs"] = outputs
    out["liaison"] = {key: (out.get("liaison") or {}).get(key) for key in LIAISON_KEYS}
    return out


def summary_view(record: dict[str, Any]) -> dict[str, Any]:
    outputs = record.get("outputs") or {}
    return {
        "scene_id": record["scene_id"],
        "region_id": record["region_id"],
        "sensor": record["sensor"],
        "image_date": record["image_date"],
        "status": record["status"],
        "progress": _progress(record),
        "created_at": record.get("created_at"),
        "finished_at": record.get("finished_at"),
        "water_area_km2": outputs.get("water_area_km2"),
        "product_name": outputs.get("product_name"),
        "pipeline_id": record.get("pipeline_id"),
    }


class ScenePipelineJobs:
    """장면 파이프라인 접수·조회·복구."""

    def __init__(self, services: PipelineServices, *, max_workers: int = 1, poll_s: float = 0.5) -> None:
        self.services = services
        self.scenes_root = services.scenes_root
        self._lock = threading.RLock()
        # (지역 id, 장면 id) → 기록. 장면 id(<yyyymmdd>_<센서>)는 지역이 달라도 같을 수 있다(같은 날 PlanetScope 가 두 지역에 온 경우).
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="scene-pipeline")
        self.runner = ScenePipelineRunner(services, lock=self._lock, save=self._save, poll_s=poll_s)
        self.recover()

    # ── 영속화 ────────────────────────────────────────────────────────────
    def _find(self, scene_id: str, region_id: str | None = None) -> dict[str, Any] | None:
        """장면 기록 하나(락을 쥔 채 부른다). 지역을 주면 그 지역 것만, 안 주면 같은 장면 id 가운데 가장 나중에 접수된 것."""

        if region_id is not None:
            return self._records.get((str(region_id), str(scene_id)))
        found = [record for (_, sid), record in self._records.items() if sid == str(scene_id)]
        if not found:
            return None
        return max(found, key=lambda record: str(record.get("created_at") or ""))

    def regions_of(self, scene_id: str) -> list[str]:
        """이 장면 id 의 기록이 있는 지역 id 목록 — 둘 이상이면 조회에 `region_id` 를 붙여야 원하는 쪽이 나온다."""

        with self._lock:
            return sorted(rid for (rid, sid) in self._records if sid == str(scene_id))

    def _save(self, record: dict[str, Any]) -> None:
        folder = Path(record["internal"]["folder"])
        write_json(folder / "status.json", record)

    def recover(self) -> list[str]:
        """디스크의 status.json 을 모두 읽어 메모리 색인을 만든다. 돌던 기록은 실패로 마감한다."""

        recovered: list[str] = []
        if not self.scenes_root.is_dir():
            return recovered
        for path in sorted(self.scenes_root.glob("*/*/status.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict) or not record.get("scene_id"):
                continue
            record.setdefault("internal", {})
            record["internal"]["folder"] = str(path.parent)
            if record.get("status") in ACTIVE_STATUSES:
                record["status"] = "failed"
                record["error"] = RESTART_ERROR
                record["finished_at"] = record.get("finished_at") or utc_now_iso()
                for step in record.get("steps") or []:
                    if step.get("status") == "running":
                        step["status"] = "failed"
                        step["detail"] = RESTART_ERROR
                        step["finished_at"] = step.get("finished_at") or record["finished_at"]
                    elif step.get("status") == "pending":
                        step["status"] = "skipped"
                        step["detail"] = RESTART_ERROR
                record.setdefault("warnings", []).append(RESTART_ERROR)
                try:
                    self._save(record)
                except OSError:
                    pass
                recovered.append(str(record["scene_id"]))
            with self._lock:
                # 폴더가 <지역>/<장면> 이라 한 지역에 같은 장면 기록은 하나뿐이다. 지역이 다르면 둘 다 남는다
                self._records[(str(record.get("region_id") or path.parent.parent.name), str(record["scene_id"]))] = record
        return recovered

    # ── 접수 ──────────────────────────────────────────────────────────────
    def active(self, scene_id: str, region_id: str | None = None) -> bool:
        with self._lock:
            record = self._find(scene_id, region_id)
            return bool(record and record.get("status") in ACTIVE_STATUSES)

    def submit(self, spec: dict[str, Any]) -> dict[str, Any]:
        """검증이 끝난 접수 명세(spec)로 레코드를 만들고 작업자 스레드에 넘긴다. 돌고 있으면 409 용 예외."""

        scene_id = str(spec["scene_id"])
        region_id = str(spec["region_id"])
        folder = self.scenes_root / region_id / scene_id
        with self._lock:
            existing = self._records.get((region_id, scene_id))
            if existing is not None and existing.get("status") in ACTIVE_STATUSES:
                raise SceneConflictError(
                    f"장면 {scene_id} 의 파이프라인이 아직 진행 중입니다 "
                    f"(pipeline_id={existing.get('pipeline_id')}, status={existing.get('status')}) — 끝난 뒤 다시 제출하세요"
                )
            liaison = dict(spec.get("liaison") or {})
            record: dict[str, Any] = {
                "scene_id": scene_id,
                "region_id": region_id,
                "sensor": str(spec["sensor"]),
                "sensor_key": str(spec["sensor_key"]),
                "sensor_type": str(spec["sensor_type"]),
                "image_date": iso_date(str(spec["date_digits"])),
                "testbed": spec.get("testbed"),
                "pipeline_id": new_pipeline_id(),
                "status": "queued",
                "progress": 0.0,
                "steps": _empty_steps(),
                "outputs": {key: None for key in OUTPUT_KEYS},
                "warnings": [],
                "error": None,
                "created_at": _created_now_iso(),
                "started_at": None,
                "finished_at": None,
                "liaison": {key: liaison.get(key) for key in LIAISON_KEYS},
                "note": spec.get("note"),
                "options": {"detect": bool(spec.get("detect", True)), "predict": bool(spec.get("predict", True))},
                "internal": {
                    "folder": str(folder),
                    "work_dir": str(spec["work_dir"]),
                    "pre_source": str(spec["pre_source"]),
                    "pre_is_upload": bool(spec.get("pre_is_upload")),
                    "pre_stem": str(spec["pre_stem"]),
                    "pre_original_name": spec.get("pre_original_name"),
                    "mask_source": str(spec["mask_source"]) if spec.get("mask_source") else None,
                    "mask3_source": str(spec["mask3_source"]) if spec.get("mask3_source") else None,
                    "gt_source": str(spec["gt_source"]) if spec.get("gt_source") else None,
                    "date_digits": str(spec["date_digits"]),
                    "acquisition_stamp": str(spec["acquisition_stamp"]),
                    "testbed": spec.get("testbed"),
                    "testbed_code": spec.get("testbed_code"),
                },
            }
            self._records[(region_id, scene_id)] = record
            self._save(record)
            snapshot = public_view(record)
        self._executor.submit(self._work, record)
        return snapshot

    def _work(self, record: dict[str, Any]) -> None:
        try:
            self.runner.run(record)
        except Exception as exc:  # noqa: BLE001 - 어떤 경우에도 종료 상태를 남긴다
            with self._lock:
                record["status"] = "failed"
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["finished_at"] = utc_now_iso()
                for step in record.get("steps") or []:
                    if step.get("status") == "running":
                        step["status"] = "failed"
                        step["detail"] = record["error"]
                    elif step.get("status") == "pending":
                        step["status"] = "skipped"
                try:
                    self._save(record)
                except OSError:
                    pass

    # ── 조회 ──────────────────────────────────────────────────────────────
    def get(self, scene_id: str, region_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            record = self._find(scene_id, region_id)
            return public_view(record) if record is not None else None

    def list(self, region_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            records = [r for r in self._records.values() if region_id is None or r.get("region_id") == region_id]
            return [summary_view(r) for r in _newest_first(records)]

    def folder_for(self, scene_id: str, region_id: str | None = None) -> Path | None:
        with self._lock:
            record = self._find(scene_id, region_id)
            if record is None:
                return None
            return Path(record["internal"]["folder"])

    def known_scene_ids(self) -> set[str]:
        with self._lock:
            return {sid for (_, sid) in self._records}

    def known_scene_keys(self) -> set[tuple[str, str]]:
        with self._lock:
            return set(self._records)

    # ── 파이프라인 기록이 없는 기존 장면(내장 지역 자산 등) ───────────────────
    def _synthesize(self, region: Any, scene: dict[str, Any]) -> dict[str, Any]:
        prefix = self.services.api_prefix
        region_id = region.id
        scene_id = str(scene.get("scene_id"))
        images = scene.get("images") or {}
        date_text = iso_date(str(scene.get("date") or ""))
        has_mask = bool(scene.get("detection_available") and scene.get("source_mask"))
        levels = [
            r for r in region.satellite_levels()
            if iso_date(str(r.get("date") or "")) == date_text and str(r.get("satellite") or "").lower() == str(scene.get("sensor") or "").lower()
        ]
        registered = scene.get("registered_at")

        def step(key: str, status: str, detail: str) -> dict[str, Any]:
            return {"key": key, "label": STEP_LABELS[key], "status": status, "started_at": registered,
                    "finished_at": registered, "elapsed_s": None, "detail": detail}

        steps = [
            step("register", "done", "지역 장면 기록(scenes.json)에서 합성"),
            step("detect", "done" if has_mask else "skipped", "탐지 마스크 있음" if has_mask else "마스크 없음"),
            step("area", "done" if scene.get("frame") else "skipped",
                 f"{float(scene['water_area_km2']):.2f} km²" if scene.get("water_area_km2") is not None else "면적 없음"),
            step("levels", "done" if levels else "skipped", f"{len(levels)}지점 기록" if levels else "이 날짜의 위성 수위 기록 없음"),
            step("predict", "skipped", "파이프라인 기록 없음(기존 장면)"),
            step("deliver", "skipped", "파이프라인 기록 없음(기존 장면)"),
        ]
        outputs = {key: None for key in OUTPUT_KEYS}
        if images.get("input"):
            outputs["quicklook_url"] = f"{prefix}/regions/{region_id}/satellite/files/{images['input']}"
        if images.get("overlay"):
            outputs["overlay_url"] = f"{prefix}/regions/{region_id}/satellite/files/{images['overlay']}"
        if has_mask:
            outputs["mask_url"] = f"{prefix}/regions/{region_id}/satellite/scenes/{scene_id}/mask"
        outputs["water_area_km2"] = scene.get("water_area_km2")
        if scene.get("frame"):
            outputs["area_series_url"] = f"{prefix}/regions/{region_id}/satellite/area-series"
        if levels:
            outputs["levels_url"] = f"{prefix}/regions/{region_id}/satellite/levels?start={date_text}&end={date_text}"
        return {
            "scene_id": scene_id, "region_id": region_id, "sensor": str(scene.get("sensor") or ""),
            "sensor_type": scene.get("sensor_type"), "image_date": date_text, "pipeline_id": None,
            "status": "done", "progress": 1.0, "steps": steps, "outputs": outputs,
            "warnings": ["이 장면은 파이프라인 기록이 없어 지역 장면 기록(scenes.json)으로 합성한 상태입니다"],
            "error": None, "created_at": registered, "finished_at": registered,
            "liaison": {key: None for key in LIAISON_KEYS}, "synthesized": True,
        }

    def synthesize(self, scene_id: str, region_id: str | None = None) -> dict[str, Any] | None:
        for region in self.services.regions.list():
            if region_id is not None and region.id != region_id:
                continue
            payload = region.scenes() or {}
            for scene in payload.get("scenes") or []:
                if str(scene.get("scene_id")) == scene_id:
                    return self._synthesize(region, scene)
        return None

    def synthesize_all(self, region_id: str | None = None) -> list[dict[str, Any]]:
        known = self.known_scene_keys()
        out: list[dict[str, Any]] = []
        for region in self.services.regions.list():
            if region_id is not None and region.id != region_id:
                continue
            payload = region.scenes() or {}
            for scene in payload.get("scenes") or []:
                if (region.id, str(scene.get("scene_id"))) in known:
                    continue
                out.append(summary_view(self._synthesize(region, scene)))
        return out

    # ── ④ 화면의 모델 재예측 결과 반영 ─────────────────────────────────────────
    def record_prediction(self, scene_id: str, summary: dict[str, Any], region_id: str | None = None) -> dict[str, Any]:
        """``POST /scenes/{scene_id}/predict`` 결과를 장면 기록에 남긴다 — ``outputs.prediction_id/url`` 갱신,
        ``predictions[]`` 이력 추가, predict 단계 detail 갱신, status.json 저장(장면 폴더에 prediction.json 이 있으면 함께).

        파이프라인 기록이 없는 기존 장면(내장 지역 자산 등)은 지역 장면 기록으로 합성한 레코드를 만들어
        ``<scenes_root>/<region>/<scene_id>/status.json`` 에 처음 저장한다(``pipeline_id=null`` 유지). 모르는 장면은 KeyError.
        """

        prefix = self.services.api_prefix
        with self._lock:
            record = self._find(scene_id, region_id)
            if record is None:
                synthesized = self.synthesize(scene_id, region_id)
                if synthesized is None:
                    raise KeyError(scene_id)
                record = synthesized
                record["internal"] = {"folder": str(self.scenes_root / str(record["region_id"]) / scene_id)}
                record["warnings"] = [
                    w for w in record.get("warnings") or [] if "합성한 상태" not in str(w)
                ] + ["파이프라인 기록이 없던 기존 장면 — 모델 재예측 요청으로 장면 기록을 처음 만들었다(등록·탐지 단계는 지역 장면 기록에서 합성)"]
                self._records[(str(record["region_id"]), scene_id)] = record
            record.setdefault("internal", {})["prediction"] = summary
            record.setdefault("outputs", {})["prediction_id"] = summary["prediction_id"]
            record["outputs"]["prediction_url"] = f"{prefix}/predictions/{summary['prediction_id']}"
            record.setdefault("predictions", []).append(prediction_history_entry(summary))
            now = utc_now_iso()
            for step in record.get("steps") or []:
                if step.get("key") == "predict":
                    step["status"] = "done"
                    step["detail"] = prediction_detail(summary) + " (재예측)"
                    step["finished_at"] = now
                    if not step.get("started_at"):
                        step["started_at"] = now
            self._save(record)
            folder = Path(record["internal"]["folder"])
            if (folder / "prediction.json").is_file():
                write_json(folder / "prediction.json", summary)
            return public_view(record)

    # ── 접수 화면용 선택지 ──────────────────────────────────────────────────
    def options(self) -> dict[str, Any]:
        catalog = self.services.wbms.catalog

        def sensor_id(name: str) -> str:
            # regions[].sensors 와 sensors[].id 는 같은 표기(파일 라벨)여야 화면이 지역별 선택지를 가릴 수 있다.
            # 지역 정의·장면 등록은 표시명(Umbra)을 적으므로 카탈로그로 라벨(UMBRA)에 맞춘다. 모르는 센서는 그대로.
            key = catalog.resolve_key(name)
            return catalog.file_label(key) if key else str(name)

        regions: list[dict[str, Any]] = []
        for record in self.services.regions.list():
            satellite = record.manifest.get("satellite") or {}
            testbed = (str(satellite.get("wbms_testbed") or "").lower()) or None
            # 지역 정의의 센서 목록 + 카탈로그가 이 테스트베드에 받는 센서(인수 장면이 아직 없어도 올릴 수 있다)
            sensors: list[str] = []
            raw_names = [str(s) for s in satellite.get("sensors") or []]
            if testbed:
                raw_names += [str(p["name"]) for p in catalog.sensors.values() if testbed in (p.get("pre_dirs") or {})]
            for raw in raw_names:
                label = sensor_id(raw)
                if label not in sensors:
                    sensors.append(label)
            scenes = (record.scenes() or {}).get("scenes") or []
            regions.append({
                "id": record.id, "name": record.name, "testbed": testbed, "sensors": sensors,
                "has_gauge": bool(record.gauge_available), "satellite_available": bool(record.satellite_available),
                "detect_available": bool(testbed and testbed in catalog.testbeds), "n_scenes": len(scenes),
            })
        sensors = [
            {
                "id": catalog.file_label(key), "key": key, "name": str(profile["name"]),
                "label": f"{profile['name']} {'레이더' if str(profile['type']).upper() == 'SAR' else '광학'} 영상",
                "type": str(profile["type"]).upper(), "needs_mask": bool(profile.get("needs_mask")),
                "testbeds": sorted(profile.get("pre_dirs") or {}), "description_ko": profile.get("description_ko", ""),
                "module_sensor": catalog.module_sensor(key),
            }
            for key, profile in catalog.sensors.items()
        ]
        return {
            "regions": regions,
            "sensors": sensors,
            "note_ko": (
                "needs_mask 인 센서(SAR)는 날짜별 3-class 마스크가 없으면 가장 가까운 날짜 것을, 그것도 없으면 영상 유효 범위로 "
                "생성한 마스크(바다 없음 가정)를 쓴다(경고로 알린다). module_sensor 가 key 와 다른 센서(umbra→iceye)는 그 모델로 탐지한다."
            ),
        }

    # ── 2026-12-04 level_forecast.json 다시 만들기 ──────────────────────────────
    def _level_forecast_targets(self, region_id: str | None, scene_ids: Iterable[str] | None) -> list[dict[str, Any]]:
        wanted = {str(s) for s in scene_ids} if scene_ids is not None else None
        with self._lock:
            out = [
                {
                    "scene_id": str(r["scene_id"]), "region_id": str(r["region_id"]), "image_date": r.get("image_date"),
                    "status": r.get("status"), "folder": Path(r["internal"]["folder"]),
                }
                for r in self._records.values()
                if (region_id is None or r.get("region_id") == region_id) and (wanted is None or str(r["scene_id"]) in wanted)
            ]
        return sorted(out, key=lambda t: (t["region_id"], str(t["image_date"] or ""), t["scene_id"]))

    def _region_links(self, region_id: str) -> dict[str, Any]:
        try:
            region = self.services.regions.get(region_id)
        except Exception:  # noqa: BLE001
            return {}
        manifest = getattr(region, "manifest", None) or {}
        gauge_cfg = manifest.get("gauge") or {}
        if not gauge_cfg.get("available", True):
            return {}
        forecast_links = getattr(region, "gauge_forecast_links", None)
        if callable(forecast_links):  # 납품 단계(steps._level_forecast_payload)와 같은 지점 목록이어야 한다
            return dict(forecast_links())
        return dict(gauge_cfg.get("satellite_location_links") or {})

    def refresh_level_forecasts(
        self,
        *,
        region_id: str | None = None,
        scene_ids: Iterable[str] | None = None,
        mode: str = "needed",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """장면 폴더의 ``level_forecast.json`` 을 지금 자료로 다시 만든다(없으면 새로 만든다).

        ``mode="needed"``(기본) 는 :func:`level_forecast_refresh_reason` 이 사유를 준 장면만, ``"all"`` 은 전부.
        ``dry_run`` 은 어떤 장면이 대상인지만 돌려주고 쓰지 않는다. 돌고 있는 파이프라인의 장면과 납품 단계까지 가지 못한
        장면(폴더에 scene.json·level_forecast.json 이 없음)은 건드리지 않는다. 지상 수위계와 연결된 지점이 없는 지역은
        ``stations=[]`` 와 사유가 든 파일이 된다(납품 단계와 같은 모양).
        """

        if mode not in ("needed", "all"):
            raise ValueError("mode 는 needed 또는 all 이어야 합니다")
        started = time.monotonic()
        targets = self._level_forecast_targets(region_id, scene_ids)
        links_cache: dict[str, dict[str, Any]] = {}
        inputs_cache: dict[str, dict[str, dict[str, Any]]] = {}
        items: list[dict[str, Any]] = []
        for target in targets:
            rid, sid, folder = target["region_id"], target["scene_id"], target["folder"]
            item: dict[str, Any] = {
                "scene_id": sid, "region_id": rid, "image_date": target["image_date"],
                "action": None, "reason": None, "reason_ko": None,
            }
            items.append(item)
            path = folder / LEVEL_FORECAST_FILE
            if target["status"] in ACTIVE_STATUSES:
                item.update(action="skipped", reason="active", reason_ko="파이프라인이 돌고 있는 장면 — 끝나면 납품 단계가 새로 쓴다")
                continue
            if not path.is_file() and not (folder / "scene.json").is_file():
                item.update(action="skipped", reason="not_delivered", reason_ko="납품 단계까지 가지 못한 장면")
                continue
            if rid not in links_cache:
                links_cache[rid] = self._region_links(rid)
                inputs_cache[rid] = self.runner.level_forecast_inputs(rid) if links_cache[rid] else {}
            doc: dict[str, Any] | None = None
            if path.is_file():
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    doc = loaded if isinstance(loaded, dict) else None
                except (OSError, ValueError):
                    doc = None
            existed = path.is_file()
            reason = level_forecast_refresh_reason(
                doc, links=links_cache[rid], inputs_now=inputs_cache[rid], image_date=target["image_date"],
            )
            if doc is not None:
                item["generated_at_before"] = doc.get("generated_at")
            if reason is None and mode == "all":
                reason = "forced"
            if reason is None:
                item.update(action="fresh", n=doc.get("n") if doc else None, n_ok=doc.get("n_ok") if doc else None)
                continue
            item.update(reason=reason, reason_ko=LEVEL_FORECAST_REASONS_KO.get(reason, reason))
            if dry_run:
                item["action"] = "would_create" if not existed else "would_refresh"
                continue
            try:
                payload = self.runner._level_forecast_payload(rid, sid, str(target["image_date"] or ""))
                write_json(path, payload)
            except Exception as exc:  # noqa: BLE001 — 한 장면 실패가 나머지를 막지 않는다
                item.update(action="failed", error=str(exc) or exc.__class__.__name__)
                continue
            with self._lock:
                record = self._records.get((rid, sid))
                if record is not None and Path(record["internal"]["folder"]) == folder and record.get("status") not in ACTIVE_STATUSES:
                    files = [f for f in record["internal"].get("files") or [] if f != "status.json"]
                    if LEVEL_FORECAST_FILE not in files:
                        record["internal"]["files"] = sorted(set(files) | {LEVEL_FORECAST_FILE}) + ["status.json"]
                        try:
                            self._save(record)
                        except OSError:
                            pass
            origins = sorted({str(e.get("as_of")) for e in payload["stations"] if e.get("status") == "ok" and e.get("as_of")})
            item.update(
                action="created" if not existed else "refreshed", n=payload["n"], n_ok=payload["n_ok"],
                generated_at=payload["generated_at"], as_of=origins,
                as_of_clamped=any(bool(e.get("as_of_clamped")) for e in payload["stations"] if e.get("status") == "ok"),
                station_errors={str(e.get("station_id")): e.get("error") for e in payload["stations"] if e.get("status") != "ok"} or None,
                reason_file_ko=payload.get("reason_ko"),
            )

        def count(*actions: str) -> int:
            return sum(1 for i in items if i["action"] in actions)

        return {
            "mode": mode, "dry_run": bool(dry_run), "region_id": region_id,
            "n_scenes": len(items),
            "n_refreshed": count("refreshed"), "n_created": count("created"),
            "n_would_change": count("would_refresh", "would_create"),
            "n_fresh": count("fresh"), "n_skipped": count("skipped"), "n_failed": count("failed"),
            "elapsed_s": round(time.monotonic() - started, 2),
            "items": items,
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
