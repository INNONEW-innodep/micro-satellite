"""설치 패키지(packaging/, scripts/package/build_release.sh) 정합성 — 빌드 없이 확인할 수 있는 것만.

실제 설치는 scripts/package/build_release.sh 로 묶은 뒤 빈 디렉터리에서 ./install.sh 로 검증한다.
"""

from __future__ import annotations

import os
import re
import socket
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


def test_app_bundle_keeps_every_tracked_app_file(tmp_path: Path) -> None:
    """앱 묶음 빌더(build_app_bundle)를 실제로 돌려, 화면·API 가 읽는 파일이 빠지지 않았는지 본다.

    .dockerignore 의 슬래시 없는 이름은 묶음에서는 깊이에 상관없이 빠진다. `docs` 한 줄이
    2_time_series_prediction/docs/examples 까지 빼서, 업무 화면(8501)이 포트는 200 을 주면서
    뜨자마자 FileNotFoundError 로 멈춘 적이 있다(2026-12-11). 최상위만 뺄 것은 `/docs` 처럼 적는다.
    """
    app_dirs = ["ui_next", "pipeline_ui", "2_time_series_prediction", "regions", "backend/app", "weather_service", "scripts", "docker"]
    listed = subprocess.run(["git", "ls-files", "-z", "--", *app_dirs], cwd=ROOT, capture_output=True)
    if listed.returncode != 0 or not listed.stdout:
        pytest.skip("git 저장소가 아니다(추적 파일 목록을 알 수 없다)")
    tracked = {n for n in listed.stdout.decode("utf-8").split("\0") if n and (ROOT / n).is_file()}
    builder = (ROOT / "scripts" / "package" / "build_release.sh").read_text(encoding="utf-8")
    func = builder[builder.index("build_app_bundle() {") :]
    func = func[: func.index("\n}\n") + 3]
    script = "set -euo pipefail; VER=0.0.0; BUILD_ID=test; GIT=test; IMAGE=test; log() { :; }\n" + func + '\nbuild_app_bundle "$1"\n'
    out = tmp_path / "out"
    subprocess.run(["bash", "-c", script, "_", str(out)], cwd=ROOT, check=True, env={**os.environ, "TMPDIR": str(tmp_path)})
    members = subprocess.run(["tar", "-tzf", str(out / "watercast-app-0.0.0-test.tar.gz")], check=True, capture_output=True, text=True).stdout.splitlines()
    in_bundle = {m.split("/", 1)[1] for m in members if "/" in m and not m.endswith("/")}

    assert "2_time_series_prediction/docs/examples/02_converted_images.png" in in_bundle, "업무 화면이 뜰 때 읽는 그림이 묶음에 없다"
    allowed_out = ("pipeline_ui/screens/", "pipeline_ui/charts/")  # .dockerignore 가 일부러 빼는 것
    missing = sorted(n for n in tracked - in_bundle if not n.startswith(allowed_out))
    assert not missing, f"추적 중인 앱 파일이 묶음에서 빠졌다(.dockerignore 규칙 확인): {missing[:10]}"
    # 최상위 문서·패키징 소스·설정은 여전히 빠져 있어야 한다
    leaked = sorted(n for n in in_bundle if n.startswith(("docs/", "packaging/", "dist/", "backend/data/")) or n.rsplit("/", 1)[-1] in (".env", "DEPLOY.md"))
    assert not leaked, f"묶음에 들어가면 안 되는 것이 들어갔다: {leaked[:10]}"


def test_smoke_renders_the_work_screen_not_just_the_port() -> None:
    """화면 포트는 화면이 깨져 있어도 200 을 준다 — 스모크는 화면 스크립트를 실제로 한 번 돌려 본다."""
    smoke = (PKG / "smoke_test.sh").read_text(encoding="utf-8")
    assert "AppTest.from_file('/app/ui_next/app.py'" in smoke and 'docker exec "$NAME" python' in smoke
    assert "assert not at.exception" in smoke
    assert "${PASS}/19 통과" in smoke and smoke.count("\ncheck ") == 18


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


# ── 패치 자동 적용 도구(watercast_patch.sh) ─────────────────────────────────────
# 설치 위치를 모르는 서버에서 도구가 설치본을 찾아 무엇을 할지 정하는 부분만 본다(가짜 docker 로, 아무것도 바꾸지 않는 경로).
# 실제 적용·되돌림은 임시 설치본에서 리허설한다(작업로그 6-45).

_DOCKER_STUB = """#!/usr/bin/env bash
# 시험용 가짜 docker — $STUB/ps 의 id 목록과 $STUB/<id> 의 한 줄(이름|상태|서비스|/app 원본|작업 폴더|프로젝트|설정 파일)만 안다
case "$1" in
  info) if [ -f "$STUB/info_error" ]; then cat "$STUB/info_error" >&2; exit 1; fi; exit 0 ;;
  compose|image) exit 0 ;;
  ps) cat "$STUB/ps" 2>/dev/null; exit 0 ;;
  inspect) case "$*" in *com.docker.compose.service*) cat "$STUB/${@: -1}" 2>/dev/null || exit 1 ;; *) exit 1 ;; esac ;;
  *) exit 1 ;;
esac
"""


def _fake_install(root: Path, build: str) -> Path:
    (root / "app" / "current").mkdir(parents=True)
    for name in ("update_app.sh", "common.sh", "docker-compose.yml"):
        (root / name).write_text("", encoding="utf-8")
    (root / ".env").write_text("WATERCAST_API_PORT=1\n", encoding="utf-8")  # 닫힌 포트 — 이 머신의 다른 서비스에 묻지 않게
    (root / "app" / "current" / "VERSION.json").write_text('{"build": "%s", "git": "abc1234"}' % build, encoding="utf-8")
    return root


def _patch_kit(tmp_path: Path, build: str = "20261207153840") -> Path:
    kit = tmp_path / "kit"
    stage = tmp_path / "stage" / f"watercast-app-0.2.0-{build}"
    stage.mkdir(parents=True)
    kit.mkdir()
    (stage / "VERSION.json").write_text('{"version": "0.2.0", "build": "%s", "git": "def5678", "runtime_image": "watercast-runtime:0.2.0"}' % build, encoding="utf-8")
    name = f"watercast-app-0.2.0-{build}.tar.gz"
    subprocess.run(["tar", "-C", str(stage.parent), "-czf", str(kit / name), stage.name], check=True)
    subprocess.run(f"sha256sum {name} > {name}.sha256", shell=True, cwd=kit, check=True)
    tool = kit / "watercast_patch.sh"
    tool.write_bytes((PKG / "watercast_patch.sh").read_bytes())
    tool.chmod(0o755)
    return tool


def _run_patch_tool(tmp_path: Path, tool: Path, containers: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    stub, bindir = tmp_path / "stub", tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    bindir.mkdir(exist_ok=True)
    (bindir / "docker").write_text(_DOCKER_STUB, encoding="utf-8")
    (bindir / "docker").chmod(0o755)
    (stub / "ps").write_text("".join(f"{cid}\n" for cid in containers), encoding="utf-8")
    for cid, line in containers.items():
        (stub / cid).write_text(line + "\n", encoding="utf-8")
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "STUB": str(stub)}
    return subprocess.run([str(tool), "--search-root", str(tmp_path / "srv"), *args], capture_output=True, text=True, env=env, cwd=tmp_path)


def _container(name: str, root: Path, state: str = "running", via: Path | None = None) -> str:
    return f"/{name}|{state}|watercast|{root}/app/current|{via or root}|{(via or root).name}|{via or root}/docker-compose.yml"


def test_patch_tool_help_and_refuses_without_bundle(tmp_path: Path) -> None:
    tool = tmp_path / "watercast_patch.sh"
    tool.write_bytes((PKG / "watercast_patch.sh").read_bytes())
    tool.chmod(0o755)
    usage = subprocess.run([str(tool), "--help"], capture_output=True, text=True)
    assert usage.returncode == 0 and all(key in usage.stdout for key in ("--check", "--dir", "--all", "--install", "--no-rollback"))
    run = _run_patch_tool(tmp_path, tool, {}, "--check")  # 옆에 앱 묶음이 없다
    assert run.returncode == 3 and "앱 묶음" in run.stdout, run.stdout + run.stderr


def test_patch_tool_finds_the_running_install_wherever_it_is(tmp_path: Path) -> None:
    """설치 폴더를 알려 주지 않아도, 컨테이너가 /app 에 붙인 폴더에서 설치본을 찾고 이름·경로가 달라도 가린다."""
    tool = _patch_kit(tmp_path)
    old = _fake_install(tmp_path / "srv" / "deep" / "odd place" / "sat2", "20261026134841")
    # 패키지 설치본이 아닌 컨테이너(소스 빌드 — /app 을 붙이지 않음)는 대상이 아니다
    run = _run_patch_tool(tmp_path, tool, {"c1": _container("satellite-api", old), "c2": "/watercast|running|watercast||/src|src|/src/docker-compose.yml"}, "--check")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "설치본 1개" in run.stdout and str(old) in run.stdout and "컨테이너 satellite-api" in run.stdout
    assert "패치 적용 (20261026134841 → 20261207153840)" in run.stdout
    assert (old / "app" / "current" / "VERSION.json").read_text(encoding="utf-8").count("20261026134841") == 1  # --check 는 바꾸지 않는다
    assert not (old / "logs").exists()


def test_patch_tool_keeps_the_path_compose_was_started_from(tmp_path: Path) -> None:
    """심볼릭 링크 경로(releases/<판> ← current)로 올린 설치본은 그 경로로 다뤄야 같은 compose 프로젝트로 다시 뜬다."""
    tool = _patch_kit(tmp_path)
    real = _fake_install(tmp_path / "srv" / "releases" / "watercast-0.2.0-20261026", "20261026134841")
    link = tmp_path / "srv" / "current"
    link.symlink_to(real, target_is_directory=True)
    run = _run_patch_tool(tmp_path, tool, {"c1": _container("watercast", real, via=link)}, "--check")
    assert run.returncode == 0 and "설치본 1개" in run.stdout, run.stdout + run.stderr
    assert f"[1] {link}\n" in run.stdout and f"실제 경로 {real}" in run.stdout


@pytest.mark.parametrize(
    "case, code, text",
    [
        ("two_running", 2, "돌고 있는 설치본이 여러 개입니다"),
        ("stopped_only", 2, "돌고 있는 설치본이 없습니다"),
        ("nothing", 2, "설치본도 전체 패키지도 찾지 못했습니다"),
        ("stopped_and_package", 2, "--install"),
    ],
)
def test_patch_tool_stops_and_asks_when_the_target_is_not_obvious(tmp_path: Path, case: str, code: int, text: str) -> None:
    """대상이 하나로 정해지지 않으면 아무것도 바꾸지 않고 멈춘다 — 멈춰 있는 설치본을 멋대로 켜지 않는다."""
    tool = _patch_kit(tmp_path)
    srv = tmp_path / "srv"
    srv.mkdir()
    containers: dict[str, str] = {}
    roots: list[Path] = []
    if case == "two_running":
        roots = [_fake_install(srv / "a" / "watercast", "20261026134841"), _fake_install(srv / "b" / "watercast", "20261204174130")]
        containers = {"c1": _container("watercast", roots[0]), "c2": _container("watercast-test", roots[1])}
    elif case == "stopped_only":
        roots = [_fake_install(srv / "old" / "watercast", "20261026134841")]
    elif case == "stopped_and_package":  # 멈춰 있는 옛 설치본과 전체 패키지가 같이 있으면 어느 쪽인지 사람이 고른다
        roots = [_fake_install(srv / "old" / "watercast", "20261026134841")]
        _fake_full_package(srv)
    run = _run_patch_tool(tmp_path, tool, containers)
    assert run.returncode == code and text in run.stdout, run.stdout + run.stderr
    for root in roots:
        assert str(root) in run.stdout
        assert not (root / "logs").exists() and not list((root / "app").glob("*.tar.gz"))
    assert not (srv / "watercast-0.2.0-20261207").exists()  # 전체 패키지를 멋대로 풀지 않는다


def test_patch_tool_leaves_a_newer_install_alone(tmp_path: Path) -> None:
    tool = _patch_kit(tmp_path)
    newer = _fake_install(tmp_path / "srv" / "watercast", "20270101000000")
    run = _run_patch_tool(tmp_path, tool, {"c1": _container("watercast", newer)})
    assert run.returncode == 0 and "새 판입니다" in run.stdout, run.stdout + run.stderr
    assert not (newer / "logs").exists() and not list((newer / "app").glob("*.tar.gz"))


_FAKE_UPDATE_APP = """#!/usr/bin/env bash
# 시험용 가짜 update_app.sh — 실제 것처럼 app/current ↔ app/prev 를 바꾸지만 확인 단계에서 실패한다
cd "$(dirname "$0")" || exit 9
if [ "$1" = "--rollback" ]; then mv app/current app/swap && mv app/prev app/current && mv app/swap app/prev; exit 0; fi
rm -rf app/prev && mv app/current app/prev && mkdir app/new && tar -xzf "$1" -C app/new && mv app/new/* app/current && rmdir app/new
exit 1
"""


def test_patch_tool_rolls_back_and_cleans_up_when_the_new_build_fails(tmp_path: Path) -> None:
    """확인에 실패하면 적용 전 판으로 되돌리고, 실패한 판이 다음 install.sh·--rollback 의 대상이 되지 않게 치운다."""
    tool = _patch_kit(tmp_path)
    root = _fake_install(tmp_path / "srv" / "somewhere" / "watercast", "20261026134841")
    (root / "update_app.sh").write_text(_FAKE_UPDATE_APP, encoding="utf-8")
    (root / "update_app.sh").chmod(0o755)
    # 패치 묶음에 든 새 스크립트는 설치 폴더 것을 바꾸고 SHA256SUMS 도 같이 고친다 — 실패하면 둘 다 돌려놓는다
    (tool.parent / "pkg").mkdir()
    (tool.parent / "pkg" / "smoke_test.sh").write_text("# new\n", encoding="utf-8")
    (root / "smoke_test.sh").write_text("# old\n", encoding="utf-8")
    subprocess.run("sha256sum ./smoke_test.sh ./common.sh > SHA256SUMS", shell=True, cwd=root, check=True)
    sums = (root / "SHA256SUMS").read_text(encoding="utf-8")
    run = _run_patch_tool(tmp_path, tool, {"c1": _container("watercast", root)})
    assert run.returncode == 1, run.stdout + run.stderr
    kept = next((root / "logs").glob("patch_*"))
    assert (kept / "smoke_test.sh").read_text(encoding="utf-8") == "# old\n" and (kept / "SHA256SUMS").read_text(encoding="utf-8") == sums
    assert (root / "smoke_test.sh").read_text(encoding="utf-8") == "# old\n" and (root / "SHA256SUMS").read_text(encoding="utf-8") == sums
    assert "패치 적용 실패" in run.stdout and "되돌림 완료" in run.stdout
    assert '"20261026134841"' in (root / "app" / "current" / "VERSION.json").read_text(encoding="utf-8")
    assert (root / "app" / "failed_20261207153840" / "VERSION.json").is_file() and not (root / "app" / "prev").exists()
    assert not list((root / "app").glob("*.tar.gz*"))  # 실패한 묶음 파일을 app/ 에 남기지 않는다
    assert (root / ".env").read_text(encoding="utf-8") == "WATERCAST_API_PORT=1\n"


# ── 전체 패키지만 옮겨 둔 서버(설치본 없음): 옵션 없이 실행해도 풀기 → 패치 넣기 → 처음 설치까지 간다 ──

_FAKE_INSTALL_SH = """#!/usr/bin/env bash
# 시험용 가짜 install.sh — app/ 에서 번호가 가장 높은 묶음을 app/current 로 풀고, .env 의 포트에서 health 를 답한다
set -e
mkdir -p app/current logs www/api/v1
bundle=$(ls app/watercast-app-*.tar.gz | sort | tail -1)
tar -xzf "$bundle" -C app/current --strip-components=1
echo "가짜 설치: $(basename "$bundle") 적재" | tee logs/install_20261210_000000.log
[ ! -f FAIL_INSTALL ] || { echo "4/7 런타임 이미지 적재 실패(가짜)" | tee -a logs/install_20261210_000000.log; exit 5; }
port=$(sed -n 's/^WATERCAST_API_PORT=//p' .env)
build=$(python3 -c 'import json; print(json.load(open("app/current/VERSION.json"))["build"])')
printf '{"status": "ok", "build": {"build": "%s"}}' "$build" > www/api/v1/health
python3 -m http.server "$port" --bind 127.0.0.1 --directory www >/dev/null 2>&1 &
echo $! > server.pid
for _ in $(seq 50); do curl -fsS "http://127.0.0.1:$port/api/v1/health" >/dev/null 2>&1 && break; sleep 0.1; done
"""
_PKG_NAME = "watercast-0.2.0-20261207"


def _fake_full_package(srv: Path, fail: bool = False) -> Path:
    """설치 스크립트만 든 가짜 전체 패키지 — 서버에 tar.gz 로 옮겨만 둔 상태를 만든다(srv 는 tmp_path/srv 아래)."""
    top = next(d for d in (srv, *srv.parents) if d.name == "srv").parent
    stage = top / "pkgstage" / _PKG_NAME  # 찾는 범위(srv) 밖에서 만들어, 서버에는 tar.gz 만 있게 한다
    (stage / "app").mkdir(parents=True)
    (stage / "images").mkdir()
    for name in ("update_app.sh", "common.sh", "docker-compose.yml"):
        (stage / name).write_text("", encoding="utf-8")
    (stage / ".env.example").write_text(
        "# 설정\nWATERCAST_NAME=watercast\nWATERCAST_API_PORT=18000\nWATERCAST_UI_PORT=8501\nWATERCAST_PIPE_PORT=8502\nRUN_AS=1000:1000\nKMA_API_KEY=supersecret123\n", encoding="utf-8"
    )
    (stage / "install.sh").write_text(_FAKE_INSTALL_SH, encoding="utf-8")
    (stage / "postcheck.sh").write_text('#!/usr/bin/env bash\necho "결과: 통과 1 · 실패 0 · 주의 0"\n', encoding="utf-8")
    for name in ("install.sh", "postcheck.sh"):
        (stage / name).chmod(0o755)
    if fail:
        (stage / "FAIL_INSTALL").write_text("", encoding="utf-8")
    srv.mkdir(parents=True, exist_ok=True)
    tar = srv / f"{_PKG_NAME}.tar.gz"
    subprocess.run(["tar", "-C", str(stage.parent), "-czf", str(tar), _PKG_NAME], check=True)
    return tar


def _free_ports(n: int) -> list[str]:
    socks = [socket.socket() for _ in range(n)]
    for sock in socks:
        sock.bind(("127.0.0.1", 0))
    ports = [str(sock.getsockname()[1]) for sock in socks]
    for sock in socks:
        sock.close()
    return ports


def _port_flags() -> list[str]:
    api, ui, pipe = _free_ports(3)  # 기본 포트(18000·8501·8502)는 이 머신의 다른 서비스가 쓰고 있을 수 있다
    return ["--api-port", api, "--ui-port", ui, "--pipe-port", pipe]


def _stop_fake_server(target: Path) -> None:
    pid = target / "server.pid"
    if pid.is_file():
        subprocess.run(["kill", pid.read_text(encoding="utf-8").strip()], check=False)


def _report(tool: Path) -> tuple[Path, str]:
    files = sorted(tool.parent.glob("watercast_patch_report_*.txt"))
    assert len(files) == 1, files
    return files[0], files[0].read_text(encoding="utf-8")


def test_patch_tool_installs_from_the_packed_full_package_when_nothing_is_installed(tmp_path: Path) -> None:
    """전체 패키지가 tar.gz 그대로 있고 설치본이 없으면, 옵션(--install·--package) 없이도 풀어서 패치를 넣은 채 설치한다."""
    tool = _patch_kit(tmp_path)
    tar = _fake_full_package(tmp_path / "srv" / "from usb")
    sha = subprocess.run(["sha256sum", str(tar)], capture_output=True, text=True, check=True).stdout.split()[0]
    # tar.gz 만 옮겨 둔 서버(.sha256 없음) — 패치 묶음이 아는 크기·체크섬으로 온전한지 본다
    (tool.parent / "known_packages.txt").write_text(f"{sha}  {tar.stat().st_size}  {tar.name}\n", encoding="utf-8")
    target = tar.parent / _PKG_NAME
    flags = _port_flags()
    try:
        run = _run_patch_tool(tmp_path, tool, {}, *flags)
        out = run.stdout + run.stderr
        assert run.returncode == 0, out
        for key in ("전체 패키지로 처음 설치합니다", "크기 맞음", "전체 패키지 체크섬 일치", "패치 묶음을 app/ 에 넣음", "처음 설치 완료", "끝: 성공"):
            assert key in out, key
        env = (target / ".env").read_text(encoding="utf-8")
        assert f"WATERCAST_API_PORT={flags[1]}\n" in env and "KMA_API_KEY=supersecret123\n" in env  # 패키지의 .env.example 에서 만든다
        assert '"20261207153840"' in (target / "app" / "current" / "VERSION.json").read_text(encoding="utf-8")
        assert not (tar.parent / f".{_PKG_NAME}.extracting").exists()
        report, text = _report(tool)
        assert out.rstrip().endswith(f"기록: {report}")
        for key in ("결과       : 성공", "1. 화면에 찍힌 내용 전부", "3. docker", f"설치 폴더 {target}", "가짜 설치: watercast-app-0.2.0-20261207153840.tar.gz 적재"):
            assert key in text, key
        assert "KMA_API_KEY=<값 있음" in text and "supersecret123" not in text  # 키 값은 보낼 파일에 적지 않는다
        assert "\x1b[" not in text  # 색 코드 없이 읽을 수 있게
    finally:
        _stop_fake_server(target)


def test_patch_tool_leaves_one_file_to_send_back_when_the_install_fails(tmp_path: Path) -> None:
    """안 되면 화면 내용·설치 기록·서버 상태가 든 파일 하나를 남기고, 마지막 줄에 그 파일을 알려 준다."""
    tool = _patch_kit(tmp_path)
    tar = _fake_full_package(tmp_path / "srv", fail=True)
    run = _run_patch_tool(tmp_path, tool, {}, *_port_flags())
    out = run.stdout + run.stderr
    assert run.returncode == 1, out
    report, text = _report(tool)
    assert "끝: 실패(종료 코드 1)" in out and "마지막 오류: 설치 실패(install.sh 종료 코드 5)" in out
    assert "보낼 파일" in out.rstrip().splitlines()[-1] and str(report) in out.rstrip().splitlines()[-1]
    for key in ("결과       : 실패(종료 코드 1)", "마지막 오류: 설치 실패(install.sh 종료 코드 5)", "4/7 런타임 이미지 적재 실패(가짜)", "logs/install_20261210_000000.log (끝 250줄)"):
        assert key in text, key
    assert "supersecret123" not in text and (tar.parent / _PKG_NAME / ".env").is_file()


@pytest.mark.parametrize(
    "case, text",
    [
        ("cut", "끝까지 옮겨지지 않았습니다"),  # 23 GB 를 옮기다 끊긴 파일 — 크기만 보고 바로 안다
        ("damaged", "전체 패키지가 깨졌습니다"),
        ("port_taken", "이름·포트가 이미 쓰이고 있어 멈췄습니다"),
    ],
)
def test_patch_tool_stops_before_unpacking_when_the_package_or_ports_are_not_usable(tmp_path: Path, case: str, text: str) -> None:
    tool = _patch_kit(tmp_path)
    tar = _fake_full_package(tmp_path / "srv")
    sha = subprocess.run(["sha256sum", str(tar)], capture_output=True, text=True, check=True).stdout.split()[0]
    size = tar.stat().st_size
    flags = _port_flags()
    busy = socket.socket()
    try:
        if case == "cut":
            (tool.parent / "known_packages.txt").write_text(f"{sha}  {size + 4096}  {tar.name}\n", encoding="utf-8")
        elif case == "damaged":
            (tool.parent / "known_packages.txt").write_text(f"{'0' * 64}  {size}  {tar.name}\n", encoding="utf-8")
        else:
            busy.bind(("127.0.0.1", int(flags[1])))
            busy.listen(1)
        run = _run_patch_tool(tmp_path, tool, {}, *flags)
    finally:
        busy.close()
    out = run.stdout + run.stderr
    assert run.returncode == (2 if case == "port_taken" else 3) and text in out, out
    assert not (tar.parent / _PKG_NAME).exists()  # 풀기 전에 멈춘다
    if case == "port_taken":  # 비어 있는 포트로 다시 실행할 한 줄을 그대로 찍어 준다
        line = next(ln for ln in out.splitlines() if "--name watercast --api-port" in ln)
        assert f"--api-port {flags[1]} " not in line and f"--ui-port {flags[3]} --pipe-port {flags[5]}" in line
    _, report = _report(tool)
    assert text in report  # 멈춘 이유가 보낼 파일에도 있다


def test_patch_tool_never_suggests_the_same_port_twice(tmp_path: Path) -> None:
    """쓰이고 있는 포트 바로 다음 번호가 다른 화면의 포트여도, 찍어 주는 한 줄의 세 포트는 서로 다르다(같으면 기동이 실패한다)."""
    tool = _patch_kit(tmp_path)
    _fake_full_package(tmp_path / "srv")
    busy, nxt = socket.socket(), socket.socket()
    try:
        for base in range(41000, 41400, 7):  # 연달아 비어 있는 번호 둘을 찾는다
            try:
                busy.bind(("127.0.0.1", base))
                nxt.bind(("127.0.0.1", base + 1))
                break
            except OSError:
                busy.close(); nxt.close()
                busy, nxt = socket.socket(), socket.socket()
        else:
            pytest.skip("연달아 비어 있는 포트를 찾지 못함")
        nxt.close()
        busy.listen(1)
        other = _free_ports(1)[0]
        run = _run_patch_tool(tmp_path, tool, {}, "--api-port", str(other), "--ui-port", str(base), "--pipe-port", str(base + 1))
    finally:
        busy.close(); nxt.close()
    out = run.stdout + run.stderr
    assert run.returncode == 2, out
    line = next(ln for ln in out.splitlines() if "--name watercast --api-port" in ln)
    ports = [line.split()[line.split().index(k) + 1] for k in ("--api-port", "--ui-port", "--pipe-port")]
    assert len(set(ports)) == 3 and ports[0] == str(other) and ports[2] == str(base + 1) and ports[1] != str(base), line


def test_patch_tool_finds_the_package_next_to_the_patch_file_and_picks_a_writable_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """전체 패키지가 받은 파일 옆에만 있어도 찾고, 그 폴더에 쓸 수 없으면 받은 파일 옆에 풀어 설치한다(사람에게 묻지 않는다)."""
    if os.geteuid() == 0:
        pytest.skip("root 는 읽기 전용 폴더에도 쓸 수 있다")
    tool = _patch_kit(tmp_path)
    recv, locked = tmp_path / "recv", tmp_path / "srv" / "locked"
    recv.mkdir()
    tar = _fake_full_package(locked)
    monkeypatch.setenv("WATERCAST_PATCH_HOME", str(recv))
    locked.chmod(0o555)
    try:
        run = _run_patch_tool(tmp_path, tool, {}, *_port_flags())
    finally:
        locked.chmod(0o755)
        _stop_fake_server(recv / _PKG_NAME)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    assert f"에는 이 계정으로 쓸 수 없어 {recv} 에 풉니다" in out and (recv / _PKG_NAME / "app" / "current" / "VERSION.json").is_file()
    assert not (locked / _PKG_NAME).exists() and len(list(recv.glob("watercast_patch_report_*.txt"))) == 1  # 보낼 파일도 받은 파일 옆에

    # 찾는 범위 밖이어도 받은 파일 옆에 있는 전체 패키지는 본다(NAS 처럼 폴더 찾기가 건너뛰는 곳에 둔 경우)
    recv2 = tmp_path / "recv2"
    recv2.mkdir()
    tar.rename(recv2 / tar.name)
    monkeypatch.setenv("WATERCAST_PATCH_HOME", str(recv2))
    run = _run_patch_tool(tmp_path, tool, {}, "--check", *_port_flags())
    assert run.returncode == 0 and f"쓸 전체 패키지: {recv2 / tar.name}" in run.stdout, run.stdout + run.stderr


def test_patch_tool_prints_the_sudo_line_when_this_account_cannot_use_docker(tmp_path: Path) -> None:
    tool = _patch_kit(tmp_path)
    (tmp_path / "stub").mkdir()
    (tmp_path / "stub" / "info_error").write_text("permission denied while trying to connect to the Docker daemon socket at unix:///var/run/docker.sock\n", encoding="utf-8")
    run = _run_patch_tool(tmp_path, tool, {}, "--name", "wc2")
    out = run.stdout + run.stderr
    assert run.returncode == 3 and f"sudo {tool} --search-root {tmp_path / 'srv'} --name wc2" in out, out
    assert "docker: permission denied" in out and "보낼 파일" in out.rstrip().splitlines()[-1]
    assert "그룹 " in _report(tool)[1]  # 어느 계정·그룹으로 돌렸는지 보낼 파일에 있다


def test_patch_tool_check_previews_the_first_install_without_touching_anything(tmp_path: Path) -> None:
    tool = _patch_kit(tmp_path)
    tar = _fake_full_package(tmp_path / "srv")
    run = _run_patch_tool(tmp_path, tool, {}, "--check", *_port_flags())
    out = run.stdout + run.stderr
    assert run.returncode == 0 and "실행하면 전체 패키지로 처음 설치합니다" in out and f"쓸 전체 패키지: {tar}" in out, out
    assert "모두 비어 있음" in out and not (tar.parent / _PKG_NAME).exists()
    assert "보기만 했습니다(바꾼 것 없음)" in _report(tool)[1]


def test_patch_kit_builder_ships_tool_bundle_and_scripts_but_no_settings() -> None:
    build = (ROOT / "scripts/package/build_release.sh").read_text(encoding="utf-8")
    kit = build[build.index('if [ "$PATCH_KIT" = "1" ]; then') : build.index('if [ "$APP_ONLY" = "1" ]; then')]
    assert "--patch-kit" in build and "watercast_patch.sh" in kit and "패치_적용_안내.md" in kit and "sha256sum" in kit
    commands = "\n".join(line for line in kit.splitlines() if not line.lstrip().startswith("#"))
    assert "docker-compose" not in commands and ".env" not in commands  # 설정(.env·compose)은 설치본 것을 그대로 둔다
    tool = (PKG / "watercast_patch.sh").read_text(encoding="utf-8")
    for key in ("com.docker.compose.project.working_dir", "COMPOSE_PROJECT_NAME", "./update_app.sh --rollback --no-smoke", "LC_ALL=C sha256sum -c"):
        assert key in tool, key
    assert "KMA_API_KEY" in tool and 'echo "$v"' not in tool  # 키는 값이 아니라 이름만 다룬다
    guide = (PKG / "패치_적용_안내.md").read_text(encoding="utf-8")
    for key in ("bash watercast-patch-<버전>-<빌드>.run", ".run --check", "--install", "--dir <폴더>", "--all", "되돌", "`.env`", "watercast-patch-<버전>-<빌드>.tar.gz"):
        assert key in guide, key
    assert "make_patch_run.sh" in kit  # 받는 쪽이 한 줄로 실행하는 .run 도 같이 만든다
    assert "known_packages.txt" in kit and "known_packages.txt" in tool  # tar.gz 만 옮겨져 있어도 온전한지 확인한다


_KIT_NAME = "watercast-patch-0.2.0-20261207153840"


def _patch_run_file(tmp_path: Path) -> Path:
    """가짜 도구 하나만 든 묶음을 .run 으로 감싼다 — 감싸는 쪽(make_patch_run.sh + 머리)만 본다."""
    stage = tmp_path / "runstage" / _KIT_NAME
    stage.mkdir(parents=True)
    (stage / "watercast_patch.sh").write_text('#!/usr/bin/env bash\necho "RAN $* | CMD=$WATERCAST_PATCH_CMD | HOME=$WATERCAST_PATCH_HOME"\nexit 7\n', encoding="utf-8")
    (stage / "watercast_patch.sh").chmod(0o755)
    kit_tar = tmp_path / f"{_KIT_NAME}.tar.gz"
    subprocess.run(["tar", "-C", str(stage.parent), "-czf", str(kit_tar), _KIT_NAME], check=True)
    out = tmp_path / "received" / f"{_KIT_NAME}.run"
    out.parent.mkdir()
    subprocess.run([str(ROOT / "scripts/package/make_patch_run.sh"), str(kit_tar), str(out)], check=True)
    return out


@pytest.mark.parametrize("shell", ["bash", "sh"])
def test_patch_run_file_checks_itself_unpacks_next_to_itself_and_runs_the_tool(tmp_path: Path, shell: str) -> None:
    run = _patch_run_file(tmp_path)
    r = subprocess.run([shell, str(run), "--check", "--dir", "a b"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 7, r.stdout + r.stderr  # 도구의 종료 코드를 그대로 낸다
    assert "RAN --check --dir a b |" in r.stdout  # 옵션은 그대로 넘어간다
    assert f"CMD=bash {run} |" in r.stdout  # 도구가 다음 명령을 안내할 때 이 파일 이름으로 찍는다
    assert f"HOME={run.parent}\n" in r.stdout  # 보낼 파일(진단 묶음)은 받은 파일 옆에 남긴다
    assert (run.parent / _KIT_NAME / "watercast_patch.sh").is_file()


@pytest.mark.parametrize("damage", ["cut", "flipped"])
def test_patch_run_file_refuses_a_damaged_file_without_unpacking(tmp_path: Path, damage: str) -> None:
    run = _patch_run_file(tmp_path)
    data = bytearray(run.read_bytes())
    if damage == "cut":
        data = data[:-10]  # 끝까지 받지 못한 파일
    else:
        data[-20] ^= 0xFF  # 옮기는 중에 한 바이트가 바뀐 파일
    run.write_bytes(bytes(data))
    r = subprocess.run(["bash", str(run)], capture_output=True, text=True, cwd=tmp_path)
    # 덜 온 것과 내용이 바뀐 것을 나눠서 알려 준다(다 옮겨지길 기다릴지, 다시 받을지가 다르다)
    want = "끝까지 옮겨지지 않았습니다 — 뒤쪽 10 바이트가 없습니다" if damage == "cut" else "패치 파일이 깨졌습니다"
    assert r.returncode == 3 and want in r.stderr and "RAN" not in r.stdout, r.stderr
    assert not (run.parent / _KIT_NAME).exists()
