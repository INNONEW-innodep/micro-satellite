"""바깥(인터넷) 연결 점검 — 수집 잡이 긴 재시도에 들어가기 전에 몇 초 안에 판정한다(2026-12-04).

현장 운영서버처럼 docker bridge 네트워크에서 바깥으로 나가는 길이 막힌 곳이 있다(호스트는 되고 컨테이너만 안 됨).
그런 곳에서 WAMIS·기상청 수집 잡을 걸면 요청마다 60초 시간 초과를 여러 번 겪은 뒤에야 "0건"으로 끝나고, 왜 0건인지
잡 결과만 봐서는 알 수 없었다. 여기서는 TCP 연결 한 번으로 먼저 확인해 ``OutboundUnavailable`` 을 내고, 잡은 그 사실과
대안(호스트에서 ``scripts/refresh_feeds.py`` 로 받아서 올리기)을 그대로 적는다.

실제 수집 함수(``wamis_collect``·``fetch_hourly_rows``·``fetch_dam_rows``·ASOS 수집)의 맨 앞에서만 부른다 — 테스트가
그 함수들을 바꿔 끼우므로 테스트는 네트워크를 타지 않는다.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from typing import Any

TARGETS: dict[str, tuple[str, int, str]] = {
    "wamis": ("www.wamis.go.kr", 8080, "WAMIS(국가수자원관리종합정보시스템) 개방 API"),
    "kma": ("apis.data.go.kr", 443, "공공데이터포털(기상청 ASOS·단기예보)"),
}
ERROR_KIND = "no_outbound"
HINT_KO = (
    "이 서버(컨테이너)에서 바깥으로 나가는 연결이 되지 않습니다. 호스트에서는 되는 환경이라면 설치 폴더에서 "
    "`python3 app/current/scripts/refresh_feeds.py` 를 실행하세요(API 포트는 .env 에서 읽는다) — 호스트가 WAMIS·기상청에서 받아 "
    "이 API 로 올리고, 장면 폴더의 level_forecast.json 까지 다시 만듭니다(매일 한 번 cron 등록 권장). "
    "연결 상태는 GET /api/v1/feeds/outbound 로 확인합니다."
)
_OK_TTL_S = 120.0
_FAIL_TTL_S = 15.0
_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_lock = threading.Lock()


class OutboundUnavailable(RuntimeError):
    """수집 대상 서버에 닿지 못한다 — 재시도해도 같으니 바로 알린다."""

    error_kind = ERROR_KIND

    def __init__(self, probe: dict[str, Any]) -> None:
        self.probe = dict(probe)
        self.hint_ko = HINT_KO
        super().__init__(
            f"바깥 연결 불가: {probe.get('label') or probe.get('target')}({probe.get('host')}:{probe.get('port')}) 에 "
            f"{probe.get('elapsed_ms')} ms 안에 닿지 못했습니다 — {probe.get('error')}. {HINT_KO}"
        )


def _timeout_s() -> float:
    try:
        return max(1.0, min(30.0, float(os.getenv("WATERCAST_OUTBOUND_PROBE_TIMEOUT_S", "5"))))
    except ValueError:
        return 5.0


def _connect(host: str, port: int, timeout: float) -> str | None:
    """None = 닿음. 이름 풀이(DNS)는 소켓 시간 제한을 따르지 않으므로 호출 쪽이 스레드로 전체 시간을 묶는다."""

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return None
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def probe(target: str, *, timeout: float | None = None, use_cache: bool = True) -> dict[str, Any]:
    """``target`` (wamis|kma) 에 TCP 로 닿는지 → {target, label, host, port, reachable, elapsed_ms, error, checked_at}."""

    host, port, label = TARGETS[target]
    now = time.monotonic()
    if use_cache:
        with _lock:
            hit = _cache.get(target)
            if hit is not None and now - hit[0] <= (_OK_TTL_S if hit[1]["reachable"] else _FAIL_TTL_S):
                return dict(hit[1], cached=True)
    limit = float(timeout) if timeout is not None else _timeout_s()
    box: dict[str, Any] = {}

    def work() -> None:
        box["error"] = _connect(host, port, limit)
        box["done"] = True

    started = time.monotonic()
    thread = threading.Thread(target=work, name=f"outbound-probe-{target}", daemon=True)
    thread.start()
    thread.join(limit + 3.0)  # 이름 풀이가 길게 매달려도 여기서 끊는다
    elapsed_ms = int(round((time.monotonic() - started) * 1000))
    if not box.get("done"):
        error: str | None = f"시간 초과({limit + 3.0:.0f}초) — 이름 풀이 또는 연결이 응답하지 않음"
    else:
        error = box.get("error")
    result = {
        "target": target, "label": label, "host": host, "port": port, "reachable": error is None,
        "elapsed_ms": elapsed_ms, "error": error, "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with _lock:
        _cache[target] = (time.monotonic(), result)
    return dict(result, cached=False)


def require_outbound(target: str) -> None:
    """닿지 못하면 ``OutboundUnavailable``. 환경변수 ``WATERCAST_OUTBOUND_PROBE=0`` 이면 점검을 건너뛴다."""

    if os.getenv("WATERCAST_OUTBOUND_PROBE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    result = probe(target)
    if not result["reachable"]:
        raise OutboundUnavailable(result)


def reset_cache() -> None:
    with _lock:
        _cache.clear()


__all__ = ["ERROR_KIND", "HINT_KO", "TARGETS", "OutboundUnavailable", "probe", "require_outbound", "reset_cache"]
