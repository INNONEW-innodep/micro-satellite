#!/usr/bin/env python3
"""수위·기상 자료를 어제까지 채우고 장면 전망 파일을 다시 만든다 — 호스트에서 실행(표준 라이브러리만).

왜 호스트인가: 설치본의 API 컨테이너는 docker bridge 네트워크에 있고, 현장 서버 가운데는 bridge 에서 바깥으로
나가는 길이 막힌 곳이 있다. 그런 곳에서는 컨테이너 안의 수집 잡(``POST …/gauge/collect``)이 한 건도 받지 못한다.
호스트는 바깥에 닿으므로, 이 도구가 **호스트에서** WAMIS·기상청 자료를 받아 설치본 API(``http://127.0.0.1:18000``)의
올리기 입구로 넣는다. 컨테이너·compose·포트는 건드리지 않는다.

    # 설치 폴더에서 (처음 한 번은 2025-01-01 부터 어제까지 채운다 — 지점당 몇 초, 전체 몇 분)
    python3 app/current/scripts/refresh_feeds.py
    # 지금 상태만 보기 / 무엇을 받을지 미리 보기
    python3 app/current/scripts/refresh_feeds.py --check
    python3 app/current/scripts/refresh_feeds.py --dry-run
    # 매일 돌릴 cron 줄 출력
    python3 app/current/scripts/refresh_feeds.py --print-cron

하는 일(순서대로):
  1. ``GET /api/v1/feeds`` 로 지역·지점별 자료 끝을 읽는다.
  2. 수위(gauge): WAMIS 일 수위를 '자료 끝 - 겹침일'부터 어제(KST)까지 받아 ``POST /regions/{id}/gauge/{지점}/series`` 로 올린다.
     값은 WAMIS 발표값 그대로 올린다 — 기준면(영점표고) 변경 보정은 서버가 읽을 때 한다(``regions/<id>/gauge/datum.json``).
  3. 기준면(datum): WAMIS 관측소 제원의 영점표고가 설정과 같은지 견준다. 다르면 기준면이 또 바뀐 것이므로 크게 알린다.
  4. 기상(weather): 기상청 ASOS 일 관측을 받아 ``POST /regions/{id}/weather/daily`` 로 올린다. 인증키는 ``.env`` 의
     ``KMA_API_KEY``(또는 환경변수). 키가 없으면 건너뛴다 — 그때 기상을 쓰는 모델은 서버가 검증 차순위 모델로 대체한다.
  5. 댐(dam)·시 자료(hourly): 이미 받아 둔 지역·지점만 이어 받는다(``--hourly-init`` 으로 새로 시작할 수 있다).
  6. 장면(scenes): ``POST /scenes/level-forecast/refresh`` 로 장면 폴더의 ``level_forecast.json`` 을 지금 자료로 다시 만든다.

끝나면 지역별 상태 표를 찍는다. 종료 코드: 0 정상 · 1 일부 실패(로그 확인) · 2 API 에 닿지 못함 · 4 다른 실행이 진행 중.
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KST = dt.timezone(dt.timedelta(hours=9))
WAMIS = "http://www.wamis.go.kr:8080/wamis/openapi"
KMA_ASOS_URL = "https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
DEFAULT_PORT = "18000"
FEEDS_ALL = ("gauge", "datum", "weather", "dam", "hourly", "scenes")
DAM_FIELDS = {"rwl": "dam_level_m", "iqty": "inflow_cms", "tdqty": "outflow_cms", "edqty": "power_cms", "spdqty": "spillway_cms", "otltdqty": "other_cms", "itqty": "intake_cms", "rf": "rain_mm"}
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) watercast-refresh/1.0", "Accept": "application/json,*/*"}
DATUM_TOLERANCE_M = 0.005

QUIET = False


def say(text: str = "", *, always: bool = False) -> None:
    if always or not QUIET:
        print(text, flush=True)


def warn(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def today_kst() -> dt.date:
    return dt.datetime.now(KST).date()


def parse_day(value: Any) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def to_float(raw: Any) -> Optional[float]:
    text = str(raw if raw is not None else "").strip()
    if not text or text == "-":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


# ── 설정(.env) ───────────────────────────────────────────────────────────────────


def env_candidates(explicit: Optional[str]) -> List[Path]:
    here = Path(__file__).resolve()
    out: List[Path] = []
    if explicit:
        out.append(Path(explicit))
    for index in (3, 1):  # 설치 폴더(<pkg>/app/current/scripts) → parents[3], 저장소(<repo>/scripts) → parents[1]
        if len(here.parents) > index:
            out.append(here.parents[index] / ".env")
    out.append(Path.cwd() / ".env")
    seen, unique = set(), []
    for path in out:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def read_env_file(paths: List[Path]) -> Tuple[Dict[str, str], Optional[Path]]:
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError:
            continue
        values: Dict[str, str] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key.strip()] = value
        return values, path
    return {}, None


# ── 설치본 API (프록시를 타지 않는다) ─────────────────────────────────────────────


class ApiDown(Exception):
    pass


class Api:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method: str, path: str, body: Any = None, timeout: float = 180.0) -> Tuple[int, Any]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=timeout) as response:
                raw, status = response.read(), response.status
        except urllib.error.HTTPError as exc:
            raw, status = exc.read(), exc.code
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise ApiDown(str(getattr(exc, "reason", None) or exc))
        try:
            return status, json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            return status, {"detail": raw.decode("utf-8", "replace")[:300]}


def api_error(payload: Any) -> str:
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message_ko"):
            return str(error["message_ko"])[:400]
        if payload.get("detail") is not None:
            return str(payload["detail"])[:400]
    return str(payload)[:400]


def quote(text: str) -> str:
    return urllib.parse.quote(str(text), safe="")


# ── 바깥에서 받기 ────────────────────────────────────────────────────────────────


def read_partial(response: Any) -> Tuple[bytes, bool]:
    """본문을 조각으로 읽는다. 서버가 도중에 끊으면 그때까지 받은 것을 돌려준다(WAMIS 는 자주 끊는다)."""

    chunks: List[bytes] = []
    try:
        while True:
            piece = response.read(65536)
            if not piece:
                return b"".join(chunks), True
            chunks.append(piece)
    except (ConnectionResetError, http.client.IncompleteRead, TimeoutError, OSError):
        return b"".join(chunks), False


def fetch_text(url: str, attempts: int = 4, timeout: float = 45.0) -> Tuple[Optional[str], bool, str]:
    """→ (본문 | None, 완전한 응답인가, 마지막 오류). 완전한 JSON 을 못 받으면 가장 긴 부분 응답을 돌려준다."""

    best, last_error = "", ""
    for index in range(attempts):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw, complete = read_partial(response)
            text = raw.decode("utf-8", "replace")
            if complete and text.rstrip().endswith("}"):
                return text, True, ""
            if len(text) > len(best):
                best = text
            last_error = "응답이 중간에 끊김"
        except urllib.error.HTTPError as exc:
            last_error = "HTTP %s" % exc.code
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            last_error = str(getattr(exc, "reason", None) or exc)[:160]
        if index + 1 < attempts:
            time.sleep(1.5 * (index + 1))
    return (best or None), False, last_error


class WamisDown(Exception):
    pass


class Wamis:
    """WAMIS 개방 API(무인증). 연결 자체가 연달아 안 되면 더 묻지 않는다(지점마다 몇 분씩 기다리지 않게)."""

    def __init__(self) -> None:
        self.connect_failures = 0
        self.n_requests = 0

    def get(self, path: str) -> Tuple[Optional[str], bool, str]:
        if self.connect_failures >= 3:
            raise WamisDown("이 호스트에서 WAMIS(www.wamis.go.kr:8080)에 닿지 않습니다")
        self.n_requests += 1
        text, complete, error = fetch_text(WAMIS + path, attempts=4 if self.connect_failures == 0 else 2)
        if text is None:
            self.connect_failures += 1
            if self.connect_failures >= 3:
                raise WamisDown("이 호스트에서 WAMIS(www.wamis.go.kr:8080)에 닿지 않습니다: %s" % error)
        else:
            self.connect_failures = 0
        return text, complete, error


_DAY_ROW = re.compile(r'\{"ymd":"(\d{8})","wl":"([^"]*)"\}')
_HOUR_ROW = re.compile(r'\{"ymdh":"(\d{10})","wl":"([^"]*)"\}')
_DAM_OBJ = re.compile(r"\{[^{}]*\"obsymd\":\"(\d{8})\"[^{}]*\}")
_KV = re.compile(r'"(\w+)":"([^"]*)"')


def year_chunks(start: dt.date, end: dt.date) -> List[Tuple[dt.date, dt.date]]:
    out, year = [], start.year
    while year <= end.year:
        out.append((max(start, dt.date(year, 1, 1)), min(end, dt.date(year, 12, 31))))
        year += 1
    return out


def month_chunks(start: dt.date, end: dt.date) -> List[Tuple[dt.date, dt.date]]:
    out, cur = [], start
    while cur <= end:
        nxt = (cur.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        out.append((cur, min(end, nxt - dt.timedelta(days=1))))
        cur = nxt
    return out


def wamis_daily(wamis: Wamis, code: str, start: dt.date, end: dt.date) -> Tuple[Dict[str, float], List[str]]:
    """일 수위 → ({ISO 날짜: m}, 실패 설명). 응답이 잘리면 받은 마지막 날 다음부터 이어 받는다(행은 날짜순으로 온다)."""

    rows: Dict[str, float] = {}
    failures: List[str] = []
    for lo, hi in year_chunks(start, end):
        cursor, rounds = lo, 0
        while cursor <= hi and rounds < 6:
            rounds += 1
            text, complete, error = wamis.get("/wkw/wl_dtdata?obscd=%s&startdt=%s&enddt=%s&output=json" % (code, cursor.strftime("%Y%m%d"), hi.strftime("%Y%m%d")))
            if text is None:
                failures.append("%s~%s: %s" % (cursor, hi, error))
                break
            got = [(ymd, to_float(wl)) for ymd, wl in _DAY_ROW.findall(text)]
            for ymd, value in got:
                if value is not None:
                    rows["%s-%s-%s" % (ymd[:4], ymd[4:6], ymd[6:])] = value
            if complete:
                break
            if not got:
                failures.append("%s~%s: %s" % (cursor, hi, error or "0행"))
                break
            last = max(ymd for ymd, _ in got)
            cursor = dt.date(int(last[:4]), int(last[4:6]), int(last[6:])) + dt.timedelta(days=1)
        else:
            if cursor <= hi:
                failures.append("%s~%s: 응답이 계속 끊김" % (cursor, hi))
        time.sleep(0.3)
    return rows, failures


def wamis_hourly(wamis: Wamis, code: str, start: dt.date, end: dt.date) -> Tuple[Dict[str, float], List[str]]:
    rows: Dict[str, float] = {}
    failures: List[str] = []
    for lo, hi in month_chunks(start, end):
        text, _complete, error = wamis.get("/wkw/wl_hrdata?obscd=%s&startdt=%s&enddt=%s&output=json" % (code, lo.strftime("%Y%m%d"), hi.strftime("%Y%m%d")))
        if text is None:
            failures.append("%s: %s" % (lo.strftime("%Y-%m"), error))
            continue
        for key, wl in _HOUR_ROW.findall(text):
            value = to_float(wl)
            if value is not None:
                rows[key] = value
        time.sleep(0.3)
    return rows, failures


def wamis_dam(wamis: Wamis, code: str, start: dt.date, end: dt.date) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: Dict[str, Dict[str, Any]] = {}
    failures: List[str] = []
    for lo, hi in month_chunks(start, end):
        text, _complete, error = wamis.get("/wkd/mn_dtdata?damcd=%s&startdt=%s&enddt=%s&output=json" % (code, lo.strftime("%Y%m%d"), hi.strftime("%Y%m%d")))
        if text is None:
            failures.append("%s: %s" % (lo.strftime("%Y-%m"), error))
            continue
        for match in _DAM_OBJ.finditer(text):
            kv = dict(_KV.findall(match.group(0)))
            ymd = kv.get("obsymd") or ""
            row: Dict[str, Any] = {"date": "%s-%s-%s" % (ymd[:4], ymd[4:6], ymd[6:])}
            for src, dst in DAM_FIELDS.items():
                row[dst] = to_float(kv.get(src))
            rows[row["date"]] = row
        time.sleep(0.3)
    return [rows[key] for key in sorted(rows)], failures


def wamis_zero_elevation(wamis: Wamis, code: str) -> Tuple[Optional[float], str]:
    """관측소 제원의 영점표고(gdt, EL.m) → (값 | None, 오류)."""

    text, _complete, error = wamis.get("/wkw/wl_obsinfo?obscd=%s&output=json" % code)
    if text is None:
        return None, error
    match = re.search(r'"gdt":"([^"]*)"', text)
    value = to_float(match.group(1)) if match else None
    return value, "" if value is not None else "제원에 영점표고가 없음"


class WeatherError(Exception):
    pass


def kma_asos(key: str, station_id: str, start: dt.date, end: dt.date) -> List[Dict[str, Any]]:
    """기상청 ASOS 일 관측(공공데이터포털). 인증키가 든 주소는 어떤 메시지에도 싣지 않는다."""

    service_key = urllib.parse.unquote(key.strip())
    rows: Dict[str, Dict[str, Any]] = {}
    for lo, hi in year_chunks(start, end):
        page = 1
        while page < 50:
            params = {
                "ServiceKey": service_key, "pageNo": str(page), "numOfRows": "999", "dataType": "JSON", "dataCd": "ASOS",
                "dateCd": "DAY", "startDt": lo.strftime("%Y%m%d"), "endDt": hi.strftime("%Y%m%d"), "stnIds": str(station_id),
            }
            request = urllib.request.Request(KMA_ASOS_URL + "?" + urllib.parse.urlencode(params), headers=HEADERS)
            text, last = None, ""
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=60.0) as response:
                        text = response.read().decode("utf-8", "replace")
                    break
                except urllib.error.HTTPError as exc:
                    last = "HTTP %s" % exc.code
                    if exc.code < 500 and exc.code != 429:
                        break
                except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                    last = type(getattr(exc, "reason", None) or exc).__name__
                time.sleep(2.0 * (attempt + 1))
            if text is None:
                raise WeatherError("기상청 ASOS 요청 실패(%s). 403 이면 인증키에 'ASOS 일자료 조회' 활용신청이 없는 것" % last)
            try:
                payload = json.loads(text)
            except ValueError:
                reason = re.search(r"<(?:returnAuthMsg|errMsg|returnReasonCode)>([^<]+)<", text)
                raise WeatherError("기상청 응답이 JSON 이 아님: %s" % (reason.group(1) if reason else text[:80].replace("\n", " ")))
            header = ((payload.get("response") or {}).get("header") or {}) if isinstance(payload, dict) else {}
            code = str(header.get("resultCode", "")).strip()
            if code in ("03", "NODATA_ERROR"):
                break
            if code != "00":
                raise WeatherError("기상청 오류 %s %s" % (code or "?", str(header.get("resultMsg", ""))[:80]))
            body = (payload.get("response") or {}).get("body") or {}
            items = (body.get("items") or {}).get("item") if isinstance(body.get("items"), dict) else []
            if isinstance(items, dict):
                items = [items]
            items = items or []
            for item in items:
                day = str(item.get("tm") or "")[:10]
                if parse_day(day) is None or str(item.get("stnId", station_id)).strip() != str(station_id):
                    continue
                rows[day] = {
                    "date": day, "precipitation_mm": to_float(item.get("sumRn")), "avg_temperature_c": to_float(item.get("avgTa")),
                    "min_temperature_c": to_float(item.get("minTa")), "max_temperature_c": to_float(item.get("maxTa")),
                    "humidity_pct": to_float(item.get("avgRhm")),
                }
            total = int(to_float(body.get("totalCount")) or 0)
            if len(items) < 999 or page * 999 >= total:
                break
            page += 1
    return [rows[key] for key in sorted(rows)]


def relay_asos(relay: str, station_id: str, start: dt.date, end: dt.date) -> List[Dict[str, Any]]:
    """다른 WATERCAST 서버(기상청 키가 있는 곳)의 ``/api/v1/weather/observations`` 를 거쳐 받는다. 실측(asos)만 받는다."""

    rows: Dict[str, Dict[str, Any]] = {}
    for lo, hi in year_chunks(start, end):
        body = json.dumps({"station_id": str(station_id), "start_date": lo.isoformat(), "end_date": hi.isoformat(), "source": "asos"}).encode("utf-8")
        request = urllib.request.Request(relay.rstrip("/") + "/api/v1/weather/observations", data=body, method="POST", headers={"Content-Type": "application/json"})
        payload, last = None, ""
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=120.0) as response:
                    payload = json.loads(response.read().decode("utf-8", "replace"))
                break
            except urllib.error.HTTPError as exc:
                last = "HTTP %s" % exc.code
                if exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as exc:
                last = str(getattr(exc, "reason", None) or exc)[:120]
            time.sleep(3.0 * (attempt + 1))
        if not isinstance(payload, dict):
            raise WeatherError("기상 중계 서버 요청 실패(%s)" % last)
        if str(payload.get("source") or "") != "asos":
            raise WeatherError("기상 중계 서버가 실측이 아닌 자료(source=%r)를 돌려줘 받지 않음" % payload.get("source"))
        for item in payload.get("rows") or []:
            day = str(item.get("date") or "")[:10]
            if parse_day(day) is None:
                continue
            rows[day] = {
                "date": day, "precipitation_mm": to_float(item.get("precipitation_mm")),
                "avg_temperature_c": to_float(item.get("avg_temperature_c", item.get("temperature_c"))),
                "min_temperature_c": to_float(item.get("min_temperature_c")), "max_temperature_c": to_float(item.get("max_temperature_c")),
                "humidity_pct": to_float(item.get("humidity_pct", item.get("avg_humidity_percent"))),
            }
    return [rows[key] for key in sorted(rows)]


# ── 단계 ────────────────────────────────────────────────────────────────────────


class Run:
    def __init__(self, api: Api, args: argparse.Namespace, kma_key: str) -> None:
        self.api, self.args, self.kma_key = api, args, kma_key
        self.wamis = Wamis()
        self.today = today_kst()
        self.until = min(args.until or (self.today - dt.timedelta(days=1)), self.today - dt.timedelta(days=1))
        self.failures: List[str] = []
        self.warnings: List[str] = []
        self.summary: Dict[str, Any] = {"started_at": dt.datetime.now(KST).isoformat(timespec="seconds"), "api": api.base, "until": self.until.isoformat(), "regions": {}}
        self.wamis_down = False

    def region_block(self, region_id: str) -> Dict[str, Any]:
        return self.summary["regions"].setdefault(region_id, {})

    def fail(self, text: str) -> None:
        self.failures.append(text)
        warn("  [실패] " + text)

    def note(self, text: str) -> None:
        self.warnings.append(text)
        say("  [주의] " + text, always=True)

    # 수위 ------------------------------------------------------------------
    def gauge(self, region: Dict[str, Any]) -> None:
        region_id = region["region_id"]
        block = self.region_block(region_id).setdefault("gauge", [])
        for station in region.get("gauge", {}).get("stations") or []:
            code = str(station.get("source_code") or "")
            if not re.fullmatch(r"\d{7}", code):
                continue
            last = parse_day(station.get("last_observed"))
            start = self.args.since or (last - dt.timedelta(days=self.args.overlap_days) if last else None)
            if start is None:
                self.note("%s/%s: 자료가 없어 시작일을 정할 수 없음 — --since 로 지정" % (region_id, station["id"]))
                continue
            item: Dict[str, Any] = {"station": station["id"], "code": code, "before": station.get("last_observed"), "requested": [start.isoformat(), self.until.isoformat()]}
            block.append(item)
            if start > self.until:
                item["action"] = "up_to_date"
                continue
            if self.args.dry_run:
                item["action"] = "would_fetch"
                say("  %-14s %s  %s ~ %s 받을 예정" % (station["id"], code, start, self.until))
                continue
            if self.wamis_down:
                item["action"] = "skipped_wamis_down"
                continue
            try:
                rows, failures = wamis_daily(self.wamis, code, start, self.until)
            except WamisDown as exc:
                self.wamis_down = True
                item["action"] = "failed"
                self.fail("%s — 수위·댐·시 자료 수집을 멈춥니다" % exc)
                continue
            rows = {day: value for day, value in rows.items() if start.isoformat() <= day <= self.until.isoformat()}
            for failure in failures:
                self.fail("%s/%s(%s) 수위: %s" % (region_id, station["id"], code, failure))
            if not rows:
                item["action"] = "no_rows"
                if not failures:
                    self.note("%s/%s(%s): WAMIS 에 %s~%s 수위가 없음" % (region_id, station["id"], code, start, self.until))
                continue
            payload = {"rows": [{"date": day, "water_level_m": rows[day]} for day in sorted(rows)], "replace": False, "station": {}}
            status, result = self.api.call("POST", "/api/v1/regions/%s/gauge/%s/series" % (quote(region_id), quote(station["id"])), payload)
            if status != 200:
                item["action"] = "failed"
                self.fail("%s/%s 올리기 HTTP %s: %s" % (region_id, station["id"], status, api_error(result)))
                continue
            after = (result.get("period") or [None, None])[1]
            item.update(action="uploaded", n_rows=len(rows), after=after)
            say("  %-14s %s  %s → %s  (%d일 올림)" % (station["id"], code, station.get("last_observed"), after, len(rows)))

    # 기준면 ----------------------------------------------------------------
    def datum(self, region: Dict[str, Any]) -> None:
        if self.args.dry_run or self.wamis_down:
            return
        region_id = region["region_id"]
        block = self.region_block(region_id).setdefault("datum", [])
        for station in region.get("gauge", {}).get("stations") or []:
            datum = station.get("datum") or {}
            expected = datum.get("expected_zero_elevation_el_m")
            code = str(station.get("source_code") or "")
            if expected is None or not re.fullmatch(r"\d{7}", code):
                continue
            try:
                current, error = wamis_zero_elevation(self.wamis, code)
            except WamisDown:
                self.wamis_down = True
                return
            item = {"station": station["id"], "code": code, "expected_el_m": expected, "current_el_m": current}
            block.append(item)
            if current is None:
                item["check"] = "unknown"
                say("  %-14s 영점표고 확인 못 함(%s)" % (station["id"], error))
            elif abs(current - float(expected)) > DATUM_TOLERANCE_M:
                item["check"] = "changed"
                self.fail(
                    "%s/%s(%s) 기준면이 바뀐 것으로 보입니다 — WAMIS 영점표고 %.3f, 설정 %.3f (차 %+.3f m). 이 지점의 전망은 그만큼 어긋납니다. "
                    "regions/%s/gauge/datum.json 에 새 변경(적용 시각·단차)을 적어야 합니다(regions/README.md '기준면' 절)."
                    % (region_id, station["id"], code, current, float(expected), float(expected) - current, region_id)
                )
            else:
                item["check"] = "same"

    # 기상 ------------------------------------------------------------------
    def weather_source(self) -> Tuple[str, str]:
        choice = self.args.weather_source
        if choice == "skip":
            return "skip", "--weather-source skip"
        if choice in ("auto", "kma") and self.kma_key:
            return "kma", ""
        if choice in ("auto", "relay") and self.args.weather_relay:
            return "relay", ""
        if choice == "kma":
            return "skip", "KMA_API_KEY 가 없음(.env 또는 환경변수)"
        if choice == "relay":
            return "skip", "--weather-relay 주소가 없음"
        return "skip", "KMA_API_KEY 가 없음 — .env 에 기상청 공공데이터포털 인증키를 넣으면 받습니다"

    def weather(self, region: Dict[str, Any]) -> None:
        region_id = region["region_id"]
        weather = region.get("weather") or {}
        block = self.region_block(region_id)
        if not weather.get("available") or weather.get("synthetic") or weather.get("provider") != "KMA_ASOS" or not weather.get("station_id"):
            block["weather"] = {"action": "skipped", "reason": "기상청 실측 파일이 없는 지역"}
            return
        last = parse_day(weather.get("last_observed"))
        start = self.args.since or (last - dt.timedelta(days=min(self.args.overlap_days, 5)) if last else None)
        if start is None or start > self.until:
            block["weather"] = {"action": "up_to_date", "before": weather.get("last_observed")}
            return
        source, why = self.weather_source()
        item: Dict[str, Any] = {"station_id": weather["station_id"], "before": weather.get("last_observed"), "requested": [start.isoformat(), self.until.isoformat()], "source": source}
        block["weather"] = item
        if source == "skip":
            item.update(action="skipped", reason=why)
            return
        if self.args.dry_run:
            item["action"] = "would_fetch"
            say("  기상 %s(%s)  %s ~ %s 받을 예정(%s)" % (weather.get("station_name") or "", weather["station_id"], start, self.until, source))
            return
        try:
            rows = kma_asos(self.kma_key, weather["station_id"], start, self.until) if source == "kma" else relay_asos(self.args.weather_relay, weather["station_id"], start, self.until)
        except WeatherError as exc:
            item.update(action="failed", reason=str(exc))
            self.fail("%s 기상(%s): %s" % (region_id, weather["station_id"], exc))
            return
        if not rows:
            item["action"] = "no_rows"
            say("  기상 %s(%s)  %s~%s 새 관측 없음(기상청 일 관측은 다음 날 오전에 나온다)" % (weather.get("station_name") or "", weather["station_id"], start, self.until))
            return
        payload = {"station_id": str(weather["station_id"]), "station_name": weather.get("station_name"), "source": "host:" + ("kma_asos" if source == "kma" else "relay"), "rows": rows}
        status, result = self.api.call("POST", "/api/v1/regions/%s/weather/daily" % quote(region_id), payload)
        if status != 200:
            item.update(action="failed", reason=api_error(result))
            self.fail("%s 기상 올리기 HTTP %s: %s" % (region_id, status, api_error(result)))
            return
        after = (result.get("period") or [None, None])[1]
        item.update(action="uploaded", n_rows=len(rows), after=after)
        say("  기상 %s(%s)  %s → %s  (%d일 올림)" % (weather.get("station_name") or "", weather["station_id"], weather.get("last_observed"), after, len(rows)))

    # 댐 --------------------------------------------------------------------
    def dam(self, region: Dict[str, Any]) -> None:
        region_id = region["region_id"]
        dam = region.get("dam") or {}
        code = str(dam.get("dam_code") or "")
        last = parse_day(dam.get("last_observed"))
        if not dam.get("available") or not re.fullmatch(r"\d{7}", code) or last is None or self.wamis_down:
            return
        start = self.args.since or (last - dt.timedelta(days=self.args.overlap_days))
        if start > self.until:
            return
        item: Dict[str, Any] = {"dam_code": code, "before": dam.get("last_observed")}
        self.region_block(region_id)["dam"] = item
        if self.args.dry_run:
            item["action"] = "would_fetch"
            say("  댐 %s(%s)  %s ~ %s 받을 예정" % (dam.get("dam_name") or "", code, start, self.until))
            return
        try:
            rows, failures = wamis_dam(self.wamis, code, start, self.until)
        except WamisDown as exc:
            self.wamis_down = True
            self.fail(str(exc))
            return
        for failure in failures:
            self.fail("%s 댐(%s): %s" % (region_id, code, failure))
        rows = [row for row in rows if start.isoformat() <= row["date"] <= self.until.isoformat()]
        if not rows:
            item["action"] = "no_rows"
            return
        status, result = self.api.call("POST", "/api/v1/regions/%s/dam/daily" % quote(region_id), {"dam_code": code, "dam_name": dam.get("dam_name"), "source": "host:wamis", "rows": rows})
        if status != 200:
            item["action"] = "failed"
            self.fail("%s 댐 올리기 HTTP %s: %s" % (region_id, status, api_error(result)))
            return
        after = (result.get("period") or [None, None])[1]
        item.update(action="uploaded", n_rows=len(rows), after=after)
        say("  댐 %s(%s)  %s → %s  (%d일 올림)" % (dam.get("dam_name") or "", code, dam.get("last_observed"), after, len(rows)))

    # 시 자료 ----------------------------------------------------------------
    def hourly(self, region: Dict[str, Any]) -> None:
        region_id = region["region_id"]
        block = self.region_block(region_id).setdefault("hourly", [])
        for station in region.get("gauge", {}).get("stations") or []:
            code = str(station.get("source_code") or "")
            if not re.fullmatch(r"\d{7}", code) or self.wamis_down:
                continue
            hourly = station.get("hourly") or {}
            if hourly.get("available") and hourly.get("period"):
                key = str(hourly["period"][1])
                start = dt.date(int(key[:4]), int(key[4:6]), int(key[6:8])) - dt.timedelta(days=2)
                if self.args.hourly_init and station.get("forecast_station"):
                    # 받아 둔 자료가 DAYS 일보다 짧게 시작하면 앞쪽도 채운다(시 단위 전망은 원점 앞 37일이 있어야 학습한다)
                    first, wanted = str(hourly["period"][0]), self.today - dt.timedelta(days=self.args.hourly_init)
                    if dt.date(int(first[:4]), int(first[4:6]), int(first[6:8])) > wanted + dt.timedelta(days=1):
                        start = wanted
            elif self.args.hourly_init and station.get("forecast_station"):
                start = self.today - dt.timedelta(days=self.args.hourly_init)
            else:
                continue
            item: Dict[str, Any] = {"station": station["id"], "code": code, "before": (hourly.get("period") or [None, None])[1]}
            block.append(item)
            if self.args.dry_run:
                item["action"] = "would_fetch"
                say("  시 자료 %-10s %s  %s ~ %s 받을 예정" % (station["id"], code, start, self.today))
                continue
            try:
                rows, failures = wamis_hourly(self.wamis, code, start, self.today)
            except WamisDown as exc:
                self.wamis_down = True
                self.fail(str(exc))
                continue
            for failure in failures:
                self.fail("%s/%s(%s) 시 자료: %s" % (region_id, station["id"], code, failure))
            horizon = self.today.strftime("%Y%m%d") + "24"  # 오늘 24시 뒤의 시각은 관측일 수 없다
            rows = {key: value for key, value in rows.items() if key <= horizon}
            if not rows:
                item["action"] = "no_rows"
                continue
            keys, after, ok = sorted(rows), None, True
            for index in range(0, len(keys), 50000):
                part = [[key, rows[key]] for key in keys[index:index + 50000]]
                status, result = self.api.call("POST", "/api/v1/regions/%s/gauge/%s/hourly" % (quote(region_id), quote(station["id"])), {"rows": part, "code": code})
                if status != 200:
                    ok = False
                    self.fail("%s/%s 시 자료 올리기 HTTP %s: %s" % (region_id, station["id"], status, api_error(result)))
                    break
                after = (result.get("period") or [None, None])[1]
            item.update(action="uploaded" if ok else "failed", n_rows=len(rows), after=after)
            if ok:
                say("  시 자료 %-10s %s  %s → %s  (%d시간 올림)" % (station["id"], code, item["before"], after, len(rows)))

    # 장면 전망 파일 ----------------------------------------------------------
    def scenes(self, region_ids: Optional[List[str]]) -> None:
        targets: List[Optional[str]] = list(region_ids) if region_ids else [None]
        total = {"n_scenes": 0, "n_refreshed": 0, "n_created": 0, "n_fresh": 0, "n_skipped": 0, "n_failed": 0, "n_would_change": 0}
        items: List[Dict[str, Any]] = []
        for region_id in targets:
            body: Dict[str, Any] = {"mode": "all" if self.args.scenes_all else "needed", "dry_run": bool(self.args.dry_run)}
            if region_id:
                body["region_id"] = region_id
            status, result = self.api.call("POST", "/api/v1/scenes/level-forecast/refresh", body, timeout=1800.0)
            if status != 200:
                self.fail("장면 전망 파일 다시 만들기 HTTP %s: %s" % (status, api_error(result)))
                continue
            for key in total:
                total[key] += int(result.get(key) or 0)
            items.extend(result.get("items") or [])
        self.summary["scenes"] = dict(total, items=[{k: i.get(k) for k in ("scene_id", "region_id", "image_date", "action", "reason", "as_of", "as_of_clamped", "n", "n_ok")} for i in items if i.get("action") != "fresh"])
        for item in items:
            if item.get("action") == "failed":
                self.fail("장면 %s 전망 파일: %s" % (item.get("scene_id"), item.get("reason_ko") or item.get("reason")))
            elif item.get("action") in ("refreshed", "created", "would_refresh", "would_create"):
                say("  %-44s 촬영 %s  %s (%s)" % (item.get("scene_id"), item.get("image_date"), {"refreshed": "다시 만듦", "created": "새로 만듦", "would_refresh": "다시 만들 예정", "would_create": "새로 만들 예정"}[item["action"]], item.get("reason_ko") or item.get("reason")))
        say("  장면 %d개: 다시 만듦 %d · 새로 만듦 %d · 그대로 %d · 건너뜀 %d · 실패 %d%s" % (
            total["n_scenes"], total["n_refreshed"], total["n_created"], total["n_fresh"], total["n_skipped"], total["n_failed"],
            " · 바뀔 예정 %d" % total["n_would_change"] if self.args.dry_run else ""))


def status_table(regions: List[Dict[str, Any]]) -> List[str]:
    lines = ["  %-16s %-12s %-12s %-10s %-6s %s" % ("지역", "수위 끝", "기상 끝", "뒤처진 지점", "장면", "상태")]
    for region in regions:
        gauge, weather, scenes = region.get("gauge") or {}, region.get("weather") or {}, region.get("scenes") or {}
        lines.append("  %-16s %-12s %-12s %-10s %-6s %s" % (
            region.get("region_id"), gauge.get("last_observed_min") or "-", weather.get("last_observed") or "-",
            "%s/%s" % (gauge.get("n_stale", "-"), gauge.get("n_forecast_stations") or gauge.get("n_stations", "-")),
            "%s/%s" % (scenes.get("n_need_refresh", 0), scenes.get("n", 0)),
            "정상" if region.get("ok") else "확인 필요",
        ))
    return lines


def print_cron(args: argparse.Namespace, env_path: Optional[Path]) -> int:
    script = Path(__file__).resolve()
    root = script.parents[3] if len(script.parents) > 3 and script.parents[1].name == "current" else script.parents[1]
    relative = script.relative_to(root) if root in script.parents else script
    log = "logs/refresh_feeds.log" if (root / "logs").is_dir() else "refresh_feeds.log"
    python = sys.executable or "/usr/bin/python3"
    extra = "" if args.api is None else " --api %s" % args.api
    print("# WATERCAST 자료 갱신 — crontab -e 에 붙여 넣는다(서버 시각이 KST 일 때). 수위는 아침에, 기상청 전날 관측은 오전 늦게 나온다.")
    print("10 7 * * *  cd %s && %s %s%s >> %s 2>&1" % (root, python, relative, extra, log))
    print("40 11 * * * cd %s && %s %s%s --feeds weather,scenes >> %s 2>&1" % (root, python, relative, extra, log))
    print("# 서버 시각이 UTC 이면 시(時)를 9 빼서 적는다: 10 22 * * * (전날) · 40 2 * * *")
    return 0


def acquire_lock(name: str) -> Any:
    try:
        import fcntl
    except ImportError:
        return True
    handle = open(os.path.join(tempfile.gettempdir(), name), "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def main(argv: Optional[List[str]] = None) -> int:
    global QUIET
    parser = argparse.ArgumentParser(description="WATERCAST 수위·기상 자료를 어제까지 채우고 장면 전망 파일을 다시 만든다(호스트에서 실행)")
    parser.add_argument("--api", help="설치본 API 주소. 기본 http://127.0.0.1:<.env 의 WATERCAST_API_PORT, 없으면 18000>")
    parser.add_argument("--regions", help="쉼표로 나눈 지역 id. 기본은 수위 자료가 있는 모든 지역")
    parser.add_argument("--feeds", default=",".join(FEEDS_ALL), help="할 일(쉼표): %s. 기본 전부" % ", ".join(FEEDS_ALL))
    parser.add_argument("--since", type=dt.date.fromisoformat, help="이 날부터 다시 받는다(YYYY-MM-DD). 기본은 지점별 자료 끝 - 겹침일")
    parser.add_argument("--until", type=dt.date.fromisoformat, help="이 날까지(YYYY-MM-DD). 기본·최대 어제(KST) — 오늘 일 평균은 아직 덜 찬 값이라 받지 않는다")
    parser.add_argument("--overlap-days", type=int, default=7, help="자료 끝에서 이만큼 겹쳐 다시 받는다(발표값 정정 반영). 기본 7")
    parser.add_argument("--weather-source", choices=("auto", "kma", "relay", "skip"), default="auto", help="auto: 키가 있으면 기상청 직접, 없고 --weather-relay 가 있으면 중계, 둘 다 없으면 건너뜀")
    parser.add_argument("--weather-relay", help="기상청 키가 있는 다른 WATERCAST 서버 주소(그 서버의 /api/v1/weather/observations 로 받는다)")
    parser.add_argument("--env-file", help=".env 경로(KMA_API_KEY·WATERCAST_API_PORT). 기본은 설치 폴더의 .env")
    parser.add_argument("--hourly-init", type=int, default=0, metavar="DAYS", help="시 자료가 없거나 DAYS 일보다 짧은 전망 지점은 최근 DAYS 일을 받는다(시 단위 전망용, 60 권장 — 37일 미만이면 직전값 유지만 나온다). 기본 0 = 이미 있는 지점만 이어 받음")
    parser.add_argument("--scenes-all", action="store_true", help="장면 전망 파일을 전부 다시 만든다(기본은 내용이 달라질 것만)")
    parser.add_argument("--dry-run", action="store_true", help="무엇을 받고 무엇을 다시 만들지만 보여 준다(받지도 쓰지도 않는다)")
    parser.add_argument("--check", action="store_true", help="지금 상태만 보여 준다. 모든 지역이 정상이면 0, 아니면 1")
    parser.add_argument("--print-cron", action="store_true", help="매일 돌릴 crontab 줄을 찍는다")
    parser.add_argument("--json-out", help="실행 요약을 이 경로에 JSON 으로 남긴다")
    parser.add_argument("--quiet", action="store_true", help="주의·실패와 마지막 표만 찍는다")
    args = parser.parse_args(argv)
    QUIET = args.quiet

    env_values, env_path = read_env_file(env_candidates(args.env_file))
    if args.print_cron:
        return print_cron(args, env_path)
    port = os.environ.get("WATERCAST_API_PORT") or env_values.get("WATERCAST_API_PORT") or DEFAULT_PORT
    api = Api(args.api or os.environ.get("WATERCAST_API") or "http://127.0.0.1:%s" % port)
    kma_key = (os.environ.get("KMA_API_KEY") or env_values.get("KMA_API_KEY") or "").strip()
    feeds = [f.strip() for f in args.feeds.split(",") if f.strip()]
    unknown = [f for f in feeds if f not in FEEDS_ALL]
    if unknown:
        parser.error("모르는 --feeds 값: %s (가능: %s)" % (", ".join(unknown), ", ".join(FEEDS_ALL)))
    wanted = [r.strip() for r in args.regions.split(",") if r.strip()] if args.regions else None

    say("[%s] WATERCAST 자료 갱신 — API %s · .env %s · 기상청 키 %s" % (
        dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"), api.base, env_path or "없음", "있음" if kma_key else "없음"), always=True)

    def load_status() -> List[Dict[str, Any]]:
        status, payload = api.call("GET", "/api/v1/feeds?gauge_only=true", timeout=300.0)
        if status == 404:
            raise ApiDown("설치된 앱이 이 도구보다 오래됐습니다(/api/v1/feeds 없음) — 먼저 ./update_app.sh 로 앱 묶음을 교체하세요")
        if status != 200:
            raise ApiDown("상태 조회 HTTP %s: %s" % (status, api_error(payload)))
        regions = payload.get("regions") or []
        if wanted:
            missing = [r for r in wanted if r not in {x.get("region_id") for x in regions}]
            if missing:
                raise ApiDown("모르는 지역(또는 수위 자료가 없는 지역): %s" % ", ".join(missing))
            regions = [r for r in regions if r.get("region_id") in wanted]
        return regions

    try:
        regions = load_status()
    except ApiDown as exc:
        warn("[실패] 설치본 API(%s)에 닿지 못했습니다: %s" % (api.base, exc))
        warn("       ./status.sh 로 컨테이너가 떠 있는지, .env 의 WATERCAST_API_PORT 가 맞는지 확인하세요(다르면 --api 로 지정).")
        return 2

    if args.check:
        for line in status_table(regions):
            say(line, always=True)
        for region in regions:
            for problem in region.get("problems_ko") or []:
                say("  - %s: %s" % (region.get("region_id"), problem), always=True)
            for note in region.get("notes_ko") or []:
                say("  · %s: (참고) %s" % (region.get("region_id"), note), always=True)
        try:
            _status, outbound = api.call("GET", "/api/v1/feeds/outbound", timeout=60.0)
            for target in outbound.get("targets") or []:
                say("  컨테이너 → %s:%s  %s" % (target.get("host"), target.get("port"), "닿음" if target.get("reachable") else "안 닿음(%s)" % target.get("error")), always=True)
        except ApiDown:
            pass
        return 0 if all(r.get("ok") for r in regions) else 1

    lock = acquire_lock("watercast_refresh_feeds_%s.lock" % re.sub(r"\W+", "_", api.base))
    if lock is None:
        warn("[중단] 다른 갱신 실행이 진행 중입니다.")
        return 4

    run = Run(api, args, kma_key)
    try:
        for region in regions:
            say("\n■ %s (%s)" % (region.get("region_name") or region["region_id"], region["region_id"]))
            if "gauge" in feeds:
                run.gauge(region)
            if "datum" in feeds:
                run.datum(region)
            if "weather" in feeds:
                run.weather(region)
            if "dam" in feeds:
                run.dam(region)
            if "hourly" in feeds:
                run.hourly(region)
        skipped = sorted({(b.get("weather") or {}).get("reason") for b in run.summary["regions"].values() if (b.get("weather") or {}).get("action") == "skipped" and (b.get("weather") or {}).get("source") == "skip"} - {None})
        if skipped:
            run.note("기상 자료는 받지 않았습니다(%s). 기상을 쓰는 모델은 서버가 검증 차순위 모델로 대체합니다(응답 fallback.reasons=weather_stale)." % "; ".join(skipped))
        if "scenes" in feeds:
            say("\n■ 장면 전망 파일(level_forecast.json)")
            run.scenes(wanted)
        final = load_status() if not args.dry_run else regions
    except ApiDown as exc:
        warn("[실패] 도중에 설치본 API 에 닿지 못했습니다: %s" % exc)
        return 2

    say("\n■ 결과 (오늘 %s, 일 자료가 있을 수 있는 가장 늦은 날 %s)" % (run.today, run.today - dt.timedelta(days=1)), always=True)
    for line in status_table(final):
        say(line, always=True)
    remaining = []
    for region in final:
        for problem in region.get("problems_ko") or []:
            remaining.append("%s: %s" % (region.get("region_id"), problem))
    if remaining and not args.dry_run:
        say("  남은 확인 사항:", always=True)
        for line in remaining:
            say("  - " + line, always=True)
    run.summary.update(
        finished_at=dt.datetime.now(KST).isoformat(timespec="seconds"), failures=run.failures, warnings=run.warnings,
        wamis_requests=run.wamis.n_requests, remaining_problems=remaining, dry_run=bool(args.dry_run),
        status=[{"region_id": r.get("region_id"), "ok": r.get("ok"), "gauge_last_min": (r.get("gauge") or {}).get("last_observed_min"), "weather_last": (r.get("weather") or {}).get("last_observed"), "scenes_need_refresh": (r.get("scenes") or {}).get("n_need_refresh")} for r in final],
    )
    if args.json_out:
        try:
            Path(args.json_out).write_text(json.dumps(run.summary, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            warn("[주의] 요약을 쓰지 못함: %s" % exc)
    if run.failures:
        say("\n[일부 실패 %d건] 위 [실패] 줄을 확인하세요. 다시 실행하면 못 받은 구간부터 이어 받습니다." % len(run.failures), always=True)
        return 1
    say("\n[완료]%s" % (" (미리 보기 — 아무것도 바꾸지 않았습니다)" if args.dry_run else ""), always=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
