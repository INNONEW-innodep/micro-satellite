"""받기 링크(/dl) — 서버 폴더의 파일을 링크 하나로 내려받게 하는 선택 기능 (2026-12-07).

설치 패키지처럼 큰 파일을 현장에서 브라우저나 curl 로 바로 받게 한다. 기본은 꺼져 있고,
환경변수 두 개가 모두 있을 때만 파일을 내준다.

    BACKEND_DOWNLOADS_DIR    내줄 파일이 있는 폴더(컨테이너 안 경로). 바로 아래 파일만 내주고 하위 폴더는 내주지 않는다.
    BACKEND_DOWNLOADS_TOKEN  링크에 들어가는 임의 문자열(16자 이상). 이 값을 아는 사람만 받는다.

    GET|HEAD /dl/{token}/{filename}

* API 인증이 아니다. /api/v1 은 그대로 인증 없이 쓰고, 이 경로만 "링크를 가진 사람"으로 좁힌다.
* 이어받기: Range 요청을 받는다(브라우저 이어받기, ``curl -C -``, ``wget -c``).
* 목록은 주지 않는다. 파일 이름을 정확히 알아야 한다.
* 토큰이 틀리거나, 파일이 없거나, 기능이 꺼져 있으면 모두 같은 404 를 준다.
* 토큰이 든 경로는 오류 기록(/api/v1/errors/recent)과 오류 로그에 남지 않는다. 이 경로 아래는
  ``errors.shown_path`` 가 ``/dl/***`` 로 가린다(받다가 끊겨 예외가 나는 경우 포함).

통합 측은 ``create_app`` 안에서

    from .downloads import mount_downloads
    mount_downloads(app)

한 줄만 호출하면 된다.
"""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse, Response

DEFAULT_PREFIX = "/dl"
ENV_DIR = "BACKEND_DOWNLOADS_DIR"
ENV_TOKEN = "BACKEND_DOWNLOADS_TOKEN"
MIN_TOKEN_LEN = 16
INLINE_SUFFIXES = {".md", ".txt", ".sha256"}  # 브라우저에서 바로 읽는 글 파일 — 나머지는 내려받기로 준다
_NAME_RE = re.compile(r"^[0-9A-Za-z가-힣][0-9A-Za-z가-힣._+-]*$")


def _not_found() -> Response:
    return PlainTextResponse("Not Found", status_code=404, headers={"Cache-Control": "no-store"})


def resolve_download(directory: Path, filename: str) -> Path | None:
    """폴더 바로 아래의 일반 파일이면 그 경로를, 아니면 None 을 돌려준다.

    하위 폴더, 숨김 파일, ``..``, 폴더 밖을 가리키는 심볼릭 링크는 내주지 않는다.
    """
    if not _NAME_RE.match(filename) or ".." in filename:
        return None
    try:
        base = directory.resolve()
        path = (base / filename).resolve()
        if path.parent != base or not path.is_file():
            return None
    except OSError:
        return None
    return path


def mount_downloads(app: FastAPI, directory: str | Path | None = None, token: str | None = None, prefix: str = DEFAULT_PREFIX) -> bool:
    """``GET|HEAD {prefix}/{token}/{filename}`` 을 붙인다. 파일을 내줄 수 있는 상태면 True 를 돌려준다.

    * ``directory`` · ``token`` 을 주지 않으면 환경변수(BACKEND_DOWNLOADS_DIR · BACKEND_DOWNLOADS_TOKEN)를 읽는다.
    * 둘 중 하나라도 없거나 폴더가 없거나 토큰이 16자보다 짧으면 꺼진 상태다. 경로는 붙지만 언제나 404 를 준다
      (꺼진 뒤에 옛 링크로 들어온 요청의 토큰도 오류 기록에 남지 않게 하려는 것).
    * OpenAPI 문서에는 노출하지 않는다(include_in_schema=False).
    """
    directory = os.getenv(ENV_DIR, "") if directory is None else directory
    token = (os.getenv(ENV_TOKEN, "") if token is None else token).strip()
    base = Path(directory) if str(directory).strip() else None
    enabled = bool(base is not None and base.is_dir() and len(token) >= MIN_TOKEN_LEN)
    prefix = "/" + prefix.strip("/")
    expected = token.encode()

    masked = list(getattr(app.state, "masked_path_prefixes", []))
    if prefix not in masked:
        masked.append(prefix)
    app.state.masked_path_prefixes = masked

    async def download(token: str, filename: str) -> Response:
        if not enabled or not secrets.compare_digest(token.encode(), expected):
            return _not_found()
        path = resolve_download(base, filename)  # type: ignore[arg-type]
        if path is None:
            return _not_found()
        if path.suffix.lower() in INLINE_SUFFIXES:
            return FileResponse(path, filename=path.name, media_type="text/plain; charset=utf-8", content_disposition_type="inline")
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    app.add_api_route(prefix + "/{token}/{filename}", download, methods=["GET", "HEAD"], include_in_schema=False, name="downloads")
    return enabled


__all__ = ["DEFAULT_PREFIX", "ENV_DIR", "ENV_TOKEN", "MIN_TOKEN_LEN", "mount_downloads", "resolve_download"]
