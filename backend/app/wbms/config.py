from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_IMAGE = "wbms:0.13"
DEFAULT_DOCKER_BIN = "docker"
DEFAULT_HANDOVER_DIR = _REPO_ROOT / "data" / "incoming" / "handover"
DEFAULT_JOBS_DIR = _REPO_ROOT / "data" / "wbms_jobs"
DEFAULT_WB_OUTPUT_DIR = _REPO_ROOT / "data" / "wbms_runs" / "wb"
DEFAULT_FUSION_WORK_DIR = _REPO_ROOT / "data" / "wbms_runs" / "fusion"
DEFAULT_SEGMENTATION_TIMEOUT_S = 3600.0  # CPU scene is ~610 s; leave generous headroom
DEFAULT_FUSION_TIMEOUT_S = 600.0  # LSTM inference is ~3 s + container/TF startup
# 이미지 안에서 저장소가 놓이는 경로(Dockerfile WORKDIR). BACKEND_CONTAINER_ROOT 로 바꿀 수 있다.
DEFAULT_CONTAINER_ROOT = Path("/app")

# ── 엔진 세대 ─────────────────────────────────────────────────────────────────
# legacy = wbms:0.13 계열(③ 이 보정표를 쓰고 ④ 는 부산 융합 LSTM).
# v2     = wbms:v2(=0.24, 2026-12-14 전달판) — 센서별 모델(Umbra 0.5 m 전용 모델 포함), 지형·가중치 기본 자리
#          (/bundle/03_dem, /model), ③ 은 보정 없이 판독값만, ④ 는 딥러닝 게이트(관측소 수위는 WAMIS 직접 조회).
# 두 세대는 명령 인자·산출 필드가 달라 산출 폴더를 섞지 않는다(v2 는 wb_v2 · <융합 폴더>_v2 를 쓴다).
ENGINE_LEGACY = "legacy"
ENGINE_V2 = "v2"
DEFAULT_V2_REF_DIR = _REPO_ROOT / "data" / "wbms_v2"
V2_GPU_MIN_FREE_MIB = 23000  # ② GPU 추론이 약 22.7 GB VRAM 을 쓴다(v2 설치 안내서) — 모자라면 auto 는 CPU 로 돈다
V2_SEGMENTATION_TIMEOUT_S = 7200.0  # CPU 8코어 실측: ICEYE 약 26~32분, Umbra 0.5 m 약 39분
V2_FUSION_TIMEOUT_S = 1800.0  # ④ 게이트는 지구의 모든 장면을 이력으로 읽는다(부산 8장면 5지점 약 90초)
_V2_MIN_VERSION = (0, 20)
_TAG_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)")


def detect_engine(image: str, override: str | None = None) -> str:
    """이미지 태그와 ``BACKEND_WBMS_ENGINE``(legacy | v2 | auto)로 엔진 세대를 정한다.

    auto(기본)는 태그를 본다 — ``v2…`` 이거나 숫자 판이 0.20 이상이면 v2, 그 밖(0.13 · 0.14 · 태그 없음)은 legacy.
    태그 이름을 다르게 붙여 올린 이미지는 ``BACKEND_WBMS_ENGINE`` 으로 직접 고른다.
    """

    choice = str(override or "").strip().lower()
    if choice in (ENGINE_LEGACY, ENGINE_V2):
        return choice
    name = str(image or "").strip()
    tag = name.rsplit(":", 1)[1] if ":" in name.rsplit("/", 1)[-1] else ""
    tag = tag.lower()
    if tag.startswith("v2"):
        return ENGINE_V2
    found = _TAG_VERSION_RE.match(tag)
    if found and (int(found.group(1)), int(found.group(2))) >= _V2_MIN_VERSION:
        return ENGINE_V2
    return ENGINE_LEGACY


def _bundle_dir_for(handover: Path) -> Path:
    return handover / "02_package" / "deploy_package" / "config" / "WBMS_Fusion_LSTM_Busan"


def _aws_csv_for(handover: Path) -> Path:
    return handover / "06_aux" / "busan_aws_2019_202004.csv"


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    return Path(raw).resolve() if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True, slots=True)
class WbmsSettings:
    """Paths and limits for driving the delivered wbms container image.

    Every path defaults to the repository handover layout and can be overridden
    with ``BACKEND_WBMS_*`` environment variables (tests point them at tmp dirs).
    """

    docker_image: str = DEFAULT_IMAGE
    docker_bin: str = DEFAULT_DOCKER_BIN
    handover_dir: Path = DEFAULT_HANDOVER_DIR
    jobs_dir: Path = DEFAULT_JOBS_DIR
    wb_output_dir: Path = DEFAULT_WB_OUTPUT_DIR
    fusion_work_dir: Path = DEFAULT_FUSION_WORK_DIR
    bundle_dir: Path = _bundle_dir_for(DEFAULT_HANDOVER_DIR)
    aws_csv: Path = _aws_csv_for(DEFAULT_HANDOVER_DIR)
    segmentation_timeout_s: float = DEFAULT_SEGMENTATION_TIMEOUT_S
    fusion_timeout_s: float = DEFAULT_FUSION_TIMEOUT_S
    # 추론 장치: cpu | gpu(여유 VRAM 부족 시 422) | auto(부족 시 CPU 폴백+경고).
    # GPU 는 vucatcher 상주 서비스와 공유라 프리플라이트가 필수다.
    gpu_mode: str = "cpu"
    gpu_min_free_mib: int = 3000
    # 연계 — 규약 파일명 산출물 디렉터리와 알고리즘 로그 API (비면 전송 안 함)
    product_dir: Path = DEFAULT_WB_OUTPUT_DIR.parent / "products"
    liaison_log_url: str | None = None
    liaison_system_code: str = "SC000000"
    liaison_algm_id: str = "AG000000"
    liaison_timeout_s: float = 5.0
    # 컨테이너 안에서 호스트 docker 데몬(docker.sock)으로 wbms 를 띄울 때의 경로 변환:
    # 호스트의 host_root(저장소 디렉터리)가 컨테이너의 container_root(/app)에 마운트돼 있다는
    # 뜻이며, docker run -v 의 호스트 경로를 그 기준으로 바꾼다(runner.translate_host_path).
    # host_root 가 None 이면(BACKEND_HOST_ROOT 미설정 = 호스트에서 직접 실행) 변환하지 않는다.
    host_root: Path | None = None
    container_root: Path = DEFAULT_CONTAINER_ROOT
    # 엔진 세대(legacy | v2)와 v2 기준 폴더 — v2 는 ``<기준>/03_dem``(지형)과 ``<기준>/model``(가중치·모델 정의)을
    # 컨테이너의 /bundle · /model 로 붙인다(v2 설치 안내서의 붙임 꼴). scripts/wbms_v2_setup.py 가 전달 묶음에서 만든다.
    engine: str = ENGINE_LEGACY
    v2_ref_dir: Path = DEFAULT_V2_REF_DIR

    @property
    def is_v2(self) -> bool:
        return self.engine == ENGINE_V2

    @property
    def model_dir(self) -> Path:
        if self.engine == ENGINE_V2:
            return self.v2_ref_dir / "model"
        return self.handover_dir / "03_model"

    @property
    def v2_dem_dir(self) -> Path:
        return self.v2_ref_dir / "03_dem"

    @property
    def mask_root(self) -> Path:
        """카탈로그 ``mask_template`` 의 기준 폴더 — legacy 는 인수 보조자료(06_aux), v2 는 기준 폴더(03_mask 가 그 안에 있다)."""

        return self.v2_ref_dir if self.engine == ENGINE_V2 else self.aux_dir

    @property
    def mask_mount(self) -> str:
        """``mask_root`` 가 컨테이너에 붙는 자리."""

        return "/bundle" if self.engine == ENGINE_V2 else "/aux"

    def v2_ref_problems(self) -> list[str]:
        """v2 기준 폴더에 빠진 것(없으면 빈 목록). 지형 세 장과 모델 폴더가 있어야 ② · ③ · ④ 가 기본 자리로 돈다."""

        problems: list[str] = []
        if not self.v2_dem_dir.is_dir() or not any(self.v2_dem_dir.glob("*.tif")):
            problems.append(f"지형 폴더가 비었거나 없음: {self.v2_dem_dir}")
        if not self.model_dir.is_dir() or not any(self.model_dir.glob("*.h5")):
            problems.append(f"모델 폴더가 비었거나 없음: {self.model_dir}")
        return problems

    @property
    def aux_dir(self) -> Path:
        return self.handover_dir / "06_aux"

    @property
    def l1_pre_dir(self) -> Path:
        return self.handover_dir / "05_l1_pre"

    @classmethod
    def from_env(cls) -> WbmsSettings:
        handover = _env_path("BACKEND_WBMS_HANDOVER_DIR", DEFAULT_HANDOVER_DIR)
        # 호스트 경로는 컨테이너 안에서 resolve 하면 안 된다(그 경로가 여기엔 없다) — 문자열 그대로.
        raw_host_root = os.getenv("BACKEND_HOST_ROOT", "").strip()
        raw_container_root = os.getenv("BACKEND_CONTAINER_ROOT", "").strip()
        image = os.getenv("BACKEND_WBMS_IMAGE", DEFAULT_IMAGE)
        engine = detect_engine(image, os.getenv("BACKEND_WBMS_ENGINE"))
        v2 = engine == ENGINE_V2
        wb_dir = _env_path("BACKEND_WBMS_WB_DIR", DEFAULT_WB_OUTPUT_DIR)
        fusion_dir = _env_path("BACKEND_WBMS_FUSION_DIR", DEFAULT_FUSION_WORK_DIR)
        if v2:
            # 옛 판 산출 폴더를 이어 쓰지 않는다 — 수체 지도·완료 표지의 뜻이 달라 섞이면 ③ · ④ 가 틀린 이력을 읽는다.
            wb_dir = _env_path("BACKEND_WBMS_V2_WB_DIR", wb_dir.parent / "wb_v2")
            fusion_dir = _env_path("BACKEND_WBMS_V2_FUSION_DIR", fusion_dir.with_name(fusion_dir.name + "_v2"))
        settings = cls(
            docker_image=image,
            docker_bin=os.getenv("BACKEND_WBMS_DOCKER_BIN", DEFAULT_DOCKER_BIN),
            handover_dir=handover,
            jobs_dir=_env_path("BACKEND_WBMS_JOBS_DIR", DEFAULT_JOBS_DIR),
            wb_output_dir=wb_dir,
            fusion_work_dir=fusion_dir,
            bundle_dir=_env_path("BACKEND_WBMS_BUNDLE_DIR", _bundle_dir_for(handover)),
            aws_csv=_env_path("BACKEND_WBMS_AWS_CSV", _aws_csv_for(handover)),
            segmentation_timeout_s=_env_float(
                "BACKEND_WBMS_SEGMENTATION_TIMEOUT_S",
                V2_SEGMENTATION_TIMEOUT_S if v2 else DEFAULT_SEGMENTATION_TIMEOUT_S,
            ),
            fusion_timeout_s=_env_float(
                "BACKEND_WBMS_FUSION_TIMEOUT_S", V2_FUSION_TIMEOUT_S if v2 else DEFAULT_FUSION_TIMEOUT_S
            ),
            gpu_mode=os.getenv("BACKEND_WBMS_GPU", "cpu").strip().lower() or "cpu",
            gpu_min_free_mib=int(
                _env_float("BACKEND_WBMS_GPU_MIN_FREE_MIB", float(V2_GPU_MIN_FREE_MIB) if v2 else 3000.0)
            ),
            product_dir=_env_path("BACKEND_WBMS_PRODUCT_DIR", _env_path("BACKEND_WBMS_WB_DIR", DEFAULT_WB_OUTPUT_DIR).parent / "products"),
            liaison_log_url=(os.getenv("BACKEND_LIAISON_LOG_URL") or "").strip() or None,
            liaison_system_code=os.getenv("BACKEND_LIAISON_SYSTEM_CODE", "SC000000").strip() or "SC000000",
            liaison_algm_id=os.getenv("BACKEND_LIAISON_ALGM_ID", "AG000000").strip() or "AG000000",
            liaison_timeout_s=_env_float("BACKEND_LIAISON_TIMEOUT_S", 5.0),
            host_root=Path(raw_host_root) if raw_host_root else None,
            container_root=Path(raw_container_root) if raw_container_root else DEFAULT_CONTAINER_ROOT,
            engine=engine,
            v2_ref_dir=_env_path("BACKEND_WBMS_V2_REF_DIR", DEFAULT_V2_REF_DIR),
        )
        # 어댑터는 설정 객체 없이 runner.docker_prefix()/resolve_gpu_device() 를 부르므로
        # 경로 변환표와 GPU 프리플라이트용 docker/이미지는 runner 모듈 전역에 넣어 둔다
        # (BACKEND_HOST_ROOT 가 비면 변환표를 비워 호스트 직접 실행과 같아진다).
        from . import runner  # 지연 import — runner 가 이 모듈의 상수를 import 한다

        runner.set_path_map(settings.container_root, settings.host_root)
        runner.set_gpu_probe(settings.docker_bin, settings.docker_image)
        return settings
