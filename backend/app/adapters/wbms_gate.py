from __future__ import annotations

import fnmatch
import json
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..wbms.catalog import WbmsCatalog, default_catalog
from ..wbms.config import WbmsSettings
from ..wbms.runner import (
    CONTAINER_MODULE_DIR,
    DockerRunner,
    docker_prefix,
    parse_ipc_events,
    summarize_failure,
)
from .wbms_segmentation import V2_SETUP_HINT, WbmsExecutionError, WbmsInputError

GATE_MODEL_ID = "wbms-fusion-gate"
GATE_STATUS_MISSING = "MISSING"
# 모듈(gate_core.SCENE_SKIP_PARTS)이 장면으로 세지 않는 폴더 — 우리도 같은 것을 뺀다
_SKIP_DIRS = frozenset({"_logs", "_superseded"})
_WB_NAME_RE = re.compile(r"^WB_(?P<tb>[^_]+)_(?P<sat>[^_]+)_(?P<stamp>\d{8}T\d{6})(?:\.tif)?$")
_DOC_KEYS = ("schema", "run_id", "correction_mode", "validation_status", "height_basis", "check_summary")


class WbmsGateAdapter:
    """④ 수위 보정(WBMS v2 게이트) — 컨테이너의 ``Correct.py`` 를 한 번 돌려 지점별 보정 수위를 읽는다.

    v2 의 ④ 는 기상 입력 LSTM 이 아니라, 같은 지점의 과거 장면 판독값과 그 날 수위계 값(WAMIS, 모듈이 직접
    받아 온다)의 관계로 새 장면의 판독값을 수위계 기준 표고(EL)로 옮긴다. 그래서 입력은 "이 테스트베드의
    수체 지도 전부"이고, 장면이 쌓일수록 보정이 달라진다.

    수체 지도는 파일마다 읽기 전용으로 ``/wb/<이름>.tif`` 에 붙인다. 폴더째 주지 않는 까닭은 셋이다.
    모듈은 같은 장면이 두 번 보이면 실행 전체를 멈추고, 대청은 위성 묶음(PlanetScope·Umbra)을 따로 돌려야
    하며, 면적만 쓰는 장면(카탈로그 ``gate_exclude``)은 입력에서 빠져야 한다.
    """

    model_id = GATE_MODEL_ID

    def __init__(self, settings: WbmsSettings, runner: DockerRunner, catalog: WbmsCatalog | None = None) -> None:
        self.settings = settings
        self.runner = runner
        self.catalog = catalog or default_catalog(getattr(settings, "engine", None))
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return bool(getattr(self.settings, "is_v2", False))

    # ── 입력 장면 ───────────────────────────────────────────────────────────
    def tb_code(self, testbed: str) -> str:
        return str(self.catalog.testbed(testbed).get("code") or testbed.capitalize())

    def group(self, testbed: str, sensor: str) -> list[str]:
        """이 센서와 함께 보정하는 센서 키 묶음(카탈로그 ``gate_groups``)."""

        return list(self.catalog.gate_group(testbed, sensor))

    def history(self, testbed: str, sensor: str) -> dict[tuple[str, str], Path]:
        """탐지 산출 폴더에서 이 묶음의 완료된 수체 지도를 모은다 — {(위성 표기, 촬영 시각): 파일}."""

        names = {self.catalog.module_name(key) for key in self.group(testbed, sensor)}
        code = self.tb_code(testbed).lower()
        excluded = self.catalog.gate_excluded(testbed)
        root = Path(self.settings.wb_output_dir)
        found: dict[tuple[str, str], Path] = {}
        if not root.is_dir():
            return found
        for tif in sorted(root.rglob("WB_*.tif")):
            folders = tif.relative_to(root).parts[:-1]
            if any(part in _SKIP_DIRS or part.startswith("_staging") for part in folders):
                continue
            match = _WB_NAME_RE.match(tif.name)
            if match is None or match["tb"].lower() != code or match["sat"] not in names:
                continue
            if any(fnmatch.fnmatch(tif.stem, pattern) or fnmatch.fnmatch(tif.name, pattern) for pattern in excluded):
                continue
            if _read_json(tif.with_name(tif.stem + "_qc.json")).get("status") != "COMPLETE":
                continue
            found.setdefault((match["sat"], match["stamp"]), tif)
        return found

    def output_dir(self, testbed: str, sensor: str) -> Path:
        return Path(self.settings.fusion_work_dir) / "gate" / testbed / "-".join(self.group(testbed, sensor))

    # ── 실행 ────────────────────────────────────────────────────────────────
    def run(
        self,
        testbed: str,
        sensor: str,
        *,
        current: Mapping[str, Path] | None = None,
        stations: list[str] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """게이트 보정을 한 번 돌린다. ``current`` 는 탐지 산출 폴더 밖의 수체 지도({WB 이름: 파일}, 업로드 마스크).

        돌려주는 값의 ``stations[loc]`` 는 ``status``(COMPLETE·FAILED·SKIPPED·MISSING)·``reason``·``records`` 를 갖는다.
        지점 일부만 실패한 실행(종료 2)은 정상 결과로 돌려주고, 실행 전체가 실패하면 WbmsExecutionError 다.
        """

        if not self.available:
            raise WbmsInputError("④ 게이트 보정은 WBMS v2 엔진에서만 돈다(BACKEND_WBMS_IMAGE)")
        problems = self.settings.v2_ref_problems()
        if problems:
            raise WbmsInputError("WBMS v2 기준 폴더가 갖춰지지 않음: " + "; ".join(problems) + f" — {V2_SETUP_HINT}")
        if testbed not in self.catalog.testbeds:
            raise WbmsInputError(f"unknown testbed '{testbed}'")
        locs = [str(s) for s in (stations or self.catalog.stations_for(testbed, sensor))]
        if not locs:
            raise WbmsInputError(f"테스트베드 '{testbed}' × '{sensor}' 에 보정할 지점이 없음")
        code = self.tb_code(testbed)
        names = {self.catalog.module_name(key) for key in self.group(testbed, sensor)}
        scenes = self.history(testbed, sensor)
        for name, path in (current or {}).items():
            match = _WB_NAME_RE.match(Path(str(name)).name)
            if match is None or match["tb"].lower() != code.lower() or match["sat"] not in names:
                raise WbmsInputError(f"④ 입력 이름이 규약(WB_{code}_<위성>_<YYYYMMDDTHHMMSS>.tif)과 다름: {name}")
            if not Path(path).is_file():
                raise WbmsInputError(f"④ 입력 수체 지도가 없음: {path}")
            scenes[(match["sat"], match["stamp"])] = Path(path)
        if not scenes:
            raise WbmsInputError(f"④ 에 넣을 수체 지도가 없음: {self.settings.wb_output_dir}")
        out_dir = self.output_dir(testbed, sensor)
        _writable(out_dir)
        mounts: list[tuple[Path, str, bool]] = [(Path(self.settings.v2_ref_dir), "/bundle", True)]
        scene_names: list[str] = []
        for (sat, stamp), path in sorted(scenes.items(), key=lambda item: (item[0][1], item[0][0])):
            scene_name = f"WB_{code}_{sat}_{stamp}.tif"
            scene_names.append(scene_name)
            mounts.append((path, f"/wb/{scene_name}", True))
        mounts.append((out_dir, "/out", False))
        argv = docker_prefix(self.settings.docker_bin, self.settings.docker_image, mounts)
        argv += [
            "python3", f"{CONTAINER_MODULE_DIR}/Correct.py",
            "--testbed", testbed, "--wb_dir", "/wb", "--output_dir", "/out",
            "--loc_id", ",".join(locs), "--force",
        ]
        limit = float(timeout_s if timeout_s is not None else getattr(self.settings, "fusion_timeout_s", 1800.0))
        with self._lock:  # 같은 출력 폴더를 두 실행이 함께 쓰면 모듈이 서로의 산출을 치운다
            result = self.runner.run(argv, timeout_s=limit)
            if result.timed_out or result.returncode not in (0, 2):
                raise WbmsExecutionError(f"④ 게이트 보정 실패: {summarize_failure(result)}")
            run_id = _run_id(result.stdout)
            outcome = {loc: self._read_station(out_dir, code, loc, run_id) for loc in locs}
        return {
            "model_id": self.model_id,
            "testbed": testbed,
            "group": self.group(testbed, sensor),
            "run_id": run_id,
            "returncode": result.returncode,
            "elapsed_s": round(float(result.elapsed_s), 1),
            "output_dir": str(out_dir),
            "scenes": scene_names,
            "stations": outcome,
        }

    def _read_station(self, out_dir: Path, code: str, loc: str, run_id: str | None) -> dict[str, Any]:
        stem = f"FUSED_{code}_{loc}"
        doc_path = out_dir / f"{stem}.json"
        qc = _read_json(out_dir / f"{stem}_qc.json")
        status = str(qc.get("status") or GATE_STATUS_MISSING)
        entry: dict[str, Any] = {
            "status": status, "reason": qc.get("reason"), "error": qc.get("error"),
            "path": str(doc_path), "records": [], "doc": {},
        }
        if status != "COMPLETE":
            return entry
        marker_run = (qc.get("runtime") or {}).get("run_id")
        if run_id and marker_run and marker_run != run_id:
            # 이번 실행이 쓴 산출이 아니다 — 옛 값을 이번 장면의 보정으로 읽지 않는다
            entry.update(status=GATE_STATUS_MISSING, reason="STALE_OUTPUT", error=f"산출의 실행 번호가 다름: {marker_run}")
            return entry
        doc = _read_json(doc_path)
        if not doc:
            entry.update(status=GATE_STATUS_MISSING, reason="NO_DOCUMENT", error=f"산출 파일을 읽지 못함: {doc_path.name}")
            return entry
        entry["records"] = [item for item in doc.get("records") or [] if isinstance(item, dict)]
        entry["doc"] = {key: doc.get(key) for key in _DOC_KEYS}
        return entry


def _writable(path: Path) -> Path:
    """wbms 컨테이너(호스트 사용자 uid)가 쓰는 폴더 — API 컨테이너가 root 로 만들어도 쓸 수 있게 연다."""

    path.mkdir(parents=True, exist_ok=True)
    try:
        for target in (path, path.parent, path.parent.parent):
            if target.is_dir() and target.name:
                target.chmod(0o777)
    except OSError:
        pass
    return path


def _run_id(stdout: str) -> str | None:
    for event in reversed(parse_ipc_events(stdout)):
        if event.get("type") == "done" and event.get("run_id"):
            return str(event["run_id"])
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}
