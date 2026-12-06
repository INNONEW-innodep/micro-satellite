"""받기 링크(/dl/{token}/{filename}) — 서버 폴더의 큰 파일을 링크 하나로 내려받기 (2026-12-07).

보는 것: (1) 기본은 꺼져 있다, (2) 켜면 첨부로 내려가고 이어받기(Range)·HEAD 가 된다,
(3) 토큰이 틀리거나 폴더 밖·숨김 파일이면 404, (4) 토큰이 오류 기록(/errors/recent)과 오류 본문에 남지 않는다,
(5) API 는 그대로 인증 없이 열려 있다.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.downloads import ENV_DIR, ENV_TOKEN, mount_downloads, resolve_download
from backend.app.errors import install_error_handlers
from backend.app.main import create_app

TOKEN = "t0ken-0123456789abcdef"
BODY = bytes(range(256)) * 40  # 10,240 B


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    d = tmp_path / "pkgs"
    d.mkdir()
    (d / "watercast-0.2.0-20261204.tar.gz").write_bytes(BODY)
    (d / "watercast-0.2.0-20261204.tar.gz.sha256").write_text("abc  watercast-0.2.0-20261204.tar.gz\n", encoding="utf-8")
    (d / "README_패키지_20261204.md").write_text("# 안내\n", encoding="utf-8")
    (d / ".secret").write_text("x", encoding="utf-8")
    (d / "sub").mkdir()
    (d / "sub" / "inner.bin").write_bytes(b"inner")
    (tmp_path / "outside.bin").write_bytes(b"outside")
    os.symlink(tmp_path / "outside.bin", d / "link.bin")
    return d


def _app(folder: Path | None, token: str | None) -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    mount_downloads(app, directory=folder if folder is not None else "", token=token if token is not None else "")
    return app


@pytest.fixture()
def client(folder: Path) -> TestClient:
    return TestClient(_app(folder, TOKEN))


def test_download_is_attachment_with_length(client: TestClient) -> None:
    res = client.get(f"/dl/{TOKEN}/watercast-0.2.0-20261204.tar.gz")
    assert res.status_code == 200
    assert res.content == BODY
    assert res.headers["content-length"] == str(len(BODY))
    assert res.headers["content-type"] == "application/octet-stream"
    assert res.headers["content-disposition"].startswith("attachment") and "watercast-0.2.0-20261204.tar.gz" in res.headers["content-disposition"]
    assert res.headers.get("accept-ranges") == "bytes"


def test_range_request_resumes(client: TestClient) -> None:
    url = f"/dl/{TOKEN}/watercast-0.2.0-20261204.tar.gz"
    res = client.get(url, headers={"Range": "bytes=1000-1999"})
    assert res.status_code == 206
    assert res.content == BODY[1000:2000]
    assert res.headers["content-range"] == f"bytes 1000-1999/{len(BODY)}"
    tail = client.get(url, headers={"Range": "bytes=10000-"})  # curl -C - 가 보내는 꼴
    assert tail.status_code == 206 and tail.content == BODY[10000:]
    assert client.get(url, headers={"Range": f"bytes={len(BODY)}-"}).status_code == 416


def test_head_gives_headers_without_body(client: TestClient) -> None:
    res = client.head(f"/dl/{TOKEN}/watercast-0.2.0-20261204.tar.gz")
    assert res.status_code == 200
    assert res.headers["content-length"] == str(len(BODY))
    assert res.content == b""


def test_text_files_open_in_browser(client: TestClient) -> None:
    sha = client.get(f"/dl/{TOKEN}/watercast-0.2.0-20261204.tar.gz.sha256")
    assert sha.status_code == 200 and sha.text.startswith("abc  ")
    assert sha.headers["content-type"].startswith("text/plain") and sha.headers["content-disposition"].startswith("inline")
    readme = client.get(f"/dl/{TOKEN}/README_패키지_20261204.md")
    assert readme.status_code == 200 and readme.text == "# 안내\n"


@pytest.mark.parametrize(
    "path",
    [
        "/dl/wrong-token-0123456789/watercast-0.2.0-20261204.tar.gz",  # 틀린 토큰
        f"/dl/{TOKEN[:-1]}/watercast-0.2.0-20261204.tar.gz",  # 한 글자 모자란 토큰
        f"/dl/{TOKEN}/none.tar.gz",  # 없는 파일
        f"/dl/{TOKEN}/.secret",  # 숨김 파일
        f"/dl/{TOKEN}/sub",  # 폴더
        f"/dl/{TOKEN}/link.bin",  # 폴더 밖을 가리키는 링크
    ],
)
def test_everything_else_is_the_same_404(client: TestClient, path: str) -> None:
    res = client.get(path)
    assert res.status_code == 404
    assert res.text == "Not Found"
    assert TOKEN not in res.text


@pytest.mark.parametrize("path", [f"/dl/{TOKEN}/..%2Foutside.bin", f"/dl/{TOKEN}/sub%2Finner.bin", f"/dl/{TOKEN}/../outside.bin"])
def test_other_folders_are_not_reachable(client: TestClient, path: str) -> None:
    """%2F 는 경로 구분자로 풀려 받기 경로와 맞지 않는다 — 일반 404 처리기로 가고 토큰은 가려진다."""
    res = client.get(path)
    assert res.status_code == 404
    assert b"outside" not in res.content and b"inner" not in res.content
    assert TOKEN not in res.text


def test_resolve_download_only_gives_plain_files_in_the_folder(folder: Path) -> None:
    assert resolve_download(folder, "watercast-0.2.0-20261204.tar.gz") == (folder / "watercast-0.2.0-20261204.tar.gz").resolve()
    for name in ("", ".", "..", ".secret", "sub", "sub/inner.bin", "../outside.bin", "link.bin", "a\\b", "none"):
        assert resolve_download(folder, name) is None, name


@pytest.mark.parametrize("token", ["", "short", None])
def test_disabled_without_folder_or_proper_token(folder: Path, token: str | None) -> None:
    app = FastAPI()
    install_error_handlers(app)
    assert mount_downloads(app, directory=folder, token=token if token is not None else "") is False
    c = TestClient(app)
    given = token or TOKEN
    assert c.get(f"/dl/{given}/watercast-0.2.0-20261204.tar.gz").status_code == 404
    app2 = FastAPI()
    assert mount_downloads(app2, directory="", token=TOKEN) is False
    assert mount_downloads(FastAPI(), directory=folder / "nope", token=TOKEN) is False
    assert TestClient(app2).get(f"/dl/{TOKEN}/watercast-0.2.0-20261204.tar.gz").status_code == 404


def test_token_never_reaches_recent_errors(client: TestClient) -> None:
    name = "watercast-0.2.0-20261204.tar.gz"
    client.get(f"/dl/{TOKEN}/none.bin")  # 404 — 예외 없이 응답
    post = client.post(f"/dl/{TOKEN}/{name}")  # 405 — 처리기를 거친다
    assert post.status_code == 405
    deep = client.get(f"/dl/{TOKEN}/sub/inner.bin")  # 경로가 맞지 않아 처리기를 거치는 404
    assert deep.status_code == 404
    for res in (post, deep):
        assert TOKEN not in res.text
        assert res.json()["error"]["path"] == "/dl/***"
    recent = client.get("/api/v1/errors/recent").text
    assert TOKEN not in recent and name not in recent
    assert "/dl/***" in recent


def test_other_paths_are_recorded_as_before(client: TestClient) -> None:
    res = client.get("/dlx/abc")
    assert res.status_code == 404 and res.json()["error"]["path"] == "/dlx/abc"
    assert "/dlx/abc" in client.get("/api/v1/errors/recent").text


def test_real_app_is_off_by_default_and_on_with_env(tmp_path: Path, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "watercast-0.2.0-20261204.tar.gz"
    monkeypatch.delenv(ENV_DIR, raising=False)
    monkeypatch.delenv(ENV_TOKEN, raising=False)
    off = TestClient(create_app(Settings(result_dir=tmp_path / "r1")))
    assert off.get(f"/dl/{TOKEN}/{name}").status_code == 404
    assert TOKEN not in off.get("/api/v1/errors/recent").text

    monkeypatch.setenv(ENV_DIR, str(folder))
    monkeypatch.setenv(ENV_TOKEN, TOKEN)
    on = TestClient(create_app(Settings(result_dir=tmp_path / "r2")))
    res = on.get(f"/dl/{TOKEN}/{name}")
    assert res.status_code == 200 and res.content == BODY
    assert on.get(f"/dl/{TOKEN}x/{name}").status_code == 404
    assert not any(p.startswith("/dl") for p in on.get("/openapi.json").json()["paths"])  # API 문서에 안 보임
    assert on.get("/api/v1/health").status_code == 200  # API 는 그대로 인증 없이
