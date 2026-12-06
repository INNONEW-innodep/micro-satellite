"""설치 패키지(packaging/, scripts/package/build_release.sh) 정합성 — 빌드 없이 확인할 수 있는 것만.

실제 설치는 scripts/package/build_release.sh 로 묶은 뒤 빈 디렉터리에서 ./install.sh 로 검증한다.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "packaging"
SCRIPTS = sorted(PKG.glob("*.sh")) + [ROOT / "scripts" / "package" / "build_release.sh"]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_shell_scripts_parse(script: Path) -> None:
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert os.access(script, os.X_OK), f"{script.name} 에 실행 권한이 없다"


def test_release_compose_uses_image_not_build_and_same_env_as_dev() -> None:
    release = (PKG / "docker-compose.yml").read_text(encoding="utf-8")
    dev = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "build:" not in release and "image: ${WATERCAST_IMAGE" in release
    # 개발 compose 가 백엔드에 주는 환경변수는 설치 compose 에도 전부 있어야 한다
    dev_keys = set(re.findall(r"^\s*- ([A-Z_]+)=", dev, re.M))
    rel_keys = set(re.findall(r"^\s*- ([A-Z_]+)=", release, re.M))
    assert dev_keys <= rel_keys, f"설치 compose 에 빠진 환경변수: {sorted(dev_keys - rel_keys)}"
    assert "./backend/data:/app/backend/data" in release and "./data:/app/data:ro" in release


def test_env_example_covers_every_variable_the_compose_reads() -> None:
    release = (PKG / "docker-compose.yml").read_text(encoding="utf-8")
    example = (PKG / ".env.example").read_text(encoding="utf-8")
    used = set(re.findall(r"\$\{([A-Z_]+)(?::-[^}]*)?\}", release))
    declared = set(re.findall(r"^([A-Z_]+)=", example, re.M))
    assert used <= declared, f".env.example 에 없는 변수: {sorted(used - declared)}"


def test_image_version_tag_matches_backend_version() -> None:
    version = re.search(r'version: str = "([^"]+)"', (ROOT / "backend/app/config.py").read_text(encoding="utf-8")).group(1)
    assert f"watercast-runtime:{version}" in (PKG / ".env.example").read_text(encoding="utf-8")
    assert f"watercast-runtime:{version}" in (PKG / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"watercast-runtime:0.2.0" in (PKG / "common.sh").read_text(encoding="utf-8")  # build_release.sh 가 sed 로 바꾸는 기준 문자열


def test_release_layout_runtime_image_plus_app_bundle() -> None:
    """2026-10-21: 런타임 이미지(의존성만) + 앱 바이너리(app/current 마운트) 분리 — 코드만 바뀌면 묶음만 교체."""
    release = (PKG / "docker-compose.yml").read_text(encoding="utf-8")
    assert release.count("./app/current:/app") == 2 and "working_dir: /app" in release  # watercast · pipeline-ui 둘 다
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS runtime" in dockerfile and "FROM runtime AS full" in dockerfile and dockerfile.index("AS runtime") < dockerfile.index("COPY . .")
    build = (ROOT / "scripts/package/build_release.sh").read_text(encoding="utf-8")
    assert "--target runtime" in build and "watercast-runtime-${VER}.tar.gz" in build and "--app-only" in build and "VERSION.json" in build
    assert "packaging/패키지_안내.md" in build and "packaging/배포_실행순서.md" in build and "packaging/현장_배포_절차.md" in build  # 문서 세 장이 묶음에 들어간다
    # 2026-12-04: 다른 모듈용 API 명세도 묶음에 넣는다(원본이 있어야 빌드가 된다)
    assert '"$OUT/연동_API_안내.md"' in build and (ROOT / "docs/liaison/3세부_연동_API_안내_2026-12-04.md").exists()
    assert "연동_API_안내.md" in (PKG / "README_설치.md").read_text(encoding="utf-8") and "연동_API_안내.md" in (PKG / "패키지_안내.md").read_text(encoding="utf-8")
    # 2026-12-04: 옛 판이 돌고 있는 서버의 판 올리기 절차(설정·운영 자료를 가져오고 옛 폴더는 남긴다)와 HOST_ROOT 점검
    field = (PKG / "현장_배포_절차.md").read_text(encoding="utf-8")
    for key in ("## 3-2.", 'cp "$OLD/.env" .env', "HOST_ROOT=|", './stop.sh', 'cp -a  "$OLD/backend/data/." backend/data/', 'cp -au "$OLD/data/." data/', "--print-cron", "되돌리기"):
        assert key in field, key
    assert "3-2절" in (PKG / "배포_실행순서.md").read_text(encoding="utf-8") and "3-2절" in (PKG / "README_설치.md").read_text(encoding="utf-8")
    assert "BACKEND_HOST_ROOT=" in (PKG / "postcheck.sh").read_text(encoding="utf-8")
    # 2026-12-07: 새 서버에 처음 설치할 때 따라 하는 한 장 — 묶음에 들어가고(파일 이름 자리표시는 빌드가 채운다) 순서의 명령이 다 있다
    first = (PKG / "처음_설치_순서.md").read_text(encoding="utf-8")
    assert "packaging/처음_설치_순서.md" in build and '"$OUT/처음_설치_순서.md"' in build and "watercast-<버전>-<날짜>" in first
    for key in ("sha256sum -c", "cp .env.example .env", "RUN_AS=", "KMA_API_KEY", "./install.sh", "./postcheck.sh", "refresh_feeds.py --check",
                "--feeds hourly --hourly-init 60", "add_gauge_station.py --region geum_daecheong --code 3008695", "--print-cron", "./gpu_check.sh", "인증이 없다"):
        assert key in first, key
    for doc in ("README_설치.md", "배포_실행순서.md", "현장_배포_절차.md", "패키지_안내.md"):
        assert "처음_설치_순서.md" in (PKG / doc).read_text(encoding="utf-8"), doc
    # 2026-10-26: 탐지 엔진(wbms 이미지·모델·입력 영상·보조자료)은 기본 포함 — 1세부 연동 패키지는 하나다. --lite 만 예외
    assert "WITH_WBMS=1; BUILD=1" in build and "--lite" in build and "wbms-0.13.tar.gz" in build and "-detect.tar.gz" not in build
    install = (PKG / "install.sh").read_text(encoding="utf-8")
    assert "images -maxdepth 1 -name 'wbms-*.tar.gz'" in install and "DETECT=1" in install
    postcheck = (PKG / "postcheck.sh").read_text(encoding="utf-8")
    assert 'req "탐지 엔진 이미지 wbms:0.13"' in postcheck and "03_model" in postcheck
    for doc in ("README_설치.md", "배포_실행순서.md", "현장_배포_절차.md", "패키지_안내.md"):
        assert "-detect.tar.gz" not in (PKG / doc).read_text(encoding="utf-8"), doc
    common = (PKG / "common.sh").read_text(encoding="utf-8")
    assert "install_app_bundle()" in common and "start_log()" in common and "on_error()" in common
    for name in ("update_app.sh", "postcheck.sh", "gpu_check.sh", "배포_실행순서.md", "패키지_안내.md", "현장_배포_절차.md"):
        assert (PKG / name).exists(), name
    assert "--rollback" in (PKG / "update_app.sh").read_text(encoding="utf-8")
    assert "logs/postcheck_" in (PKG / "postcheck.sh").read_text(encoding="utf-8") or "postcheck_" in (PKG / "postcheck.sh").read_text(encoding="utf-8")
    runbook = (PKG / "배포_실행순서.md").read_text(encoding="utf-8")
    for key in ("install.sh", "postcheck.sh", "update_app.sh", "KMA_API_KEY", "RUN_AS", "인증이 없다", "05_l1_pre"):
        assert key in runbook, key


def test_readme_mentions_every_script_and_every_env_variable() -> None:
    readme = (PKG / "README_설치.md").read_text(encoding="utf-8")
    for script in PKG.glob("*.sh"):
        if script.name == "common.sh":
            continue
        assert script.name in readme, f"README 에 {script.name} 설명이 없다"
    for key in re.findall(r"^([A-Z_]+)=", (PKG / ".env.example").read_text(encoding="utf-8"), re.M):
        if key in ("WATERCAST_IMAGE", "WATERCAST_NAME"):
            continue
        assert key.split("_PORT")[0] in readme or key in readme, f"README 에 {key} 설명이 없다"


def test_dockerignore_keeps_dist_and_secrets_out_of_the_image() -> None:
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for needed in ("dist", ".env", "backend/data", "/data", "*.h5", ".git"):
        assert needed in ignore, f".dockerignore 에 {needed} 가 없다"


@pytest.mark.parametrize(
    "case, passes, text",
    [("clean", True, "체크섬 일치"), ("redetected", True, "탐지 산출 2개"), ("corrupt", False, "체크섬 불일치"), ("missing_output", False, "체크섬 불일치")],
)
def test_install_integrity_step_passes_redetected_outputs_and_ignores_message_locale(tmp_path: Path, case: str, passes: bool, text: str) -> None:
    """install.sh 2단계: 묶음에 든 날짜를 다시 탐지해 바뀐 산출(data/wbms_runs)은 통과, 그 밖의 불일치와 빠진 파일은 실패.

    2026-12-04 서버 판 올리기 시험에서 옛 판의 다시 탐지한 산출을 가져오자 설치가 '체크섬 불일치'로 멈췄다.
    한국어 메시지 로캘에서는 sha256sum 이 OK 를 '성공'으로 찍어 모든 파일이 불일치로 보이므로 로캘도 고정한다.
    """
    body = (PKG / "install.sh").read_text(encoding="utf-8")
    step = body[body.index('log "2/7') : body.index('log "3/7')]
    assert "LC_ALL=C sha256sum -c SHA256SUMS" in step  # 한국어 번역이 없는 시험 환경에서는 아래 실행만으로 로캘 결함이 드러나지 않는다
    tif, qc = "data/wbms_runs/wb/2020/20200302/WB.tif", "data/wbms_runs/wb/2020/20200302/WB_qc.json"
    for rel, content in {"install.sh": "x", "images/a.tar.gz": "img", tif: "tif", qc: "{}", "문서.md": "doc"}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(content, encoding="utf-8")
    subprocess.run("find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS", shell=True, cwd=tmp_path, check=True)
    if case == "redetected":
        (tmp_path / tif).write_text("tif again", encoding="utf-8")
        (tmp_path / qc).write_text('{"again": 1}', encoding="utf-8")
    elif case == "corrupt":
        (tmp_path / "images/a.tar.gz").write_text("broken", encoding="utf-8")
    elif case == "missing_output":
        (tmp_path / tif).unlink()
    stubs = 'set -euo pipefail\nlog() { echo "$*"; }\nok() { echo "OK $*"; }\nfail() { echo "FAIL $*"; exit 1; }\n'
    env = {**os.environ, "LANGUAGE": "ko", "LANG": "ko_KR.UTF-8"}
    env.pop("LC_ALL", None)
    run = subprocess.run(["bash", "-c", stubs + step], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert (run.returncode == 0) is passes, run.stdout + run.stderr
    assert text in run.stdout, run.stdout
