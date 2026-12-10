#!/usr/bin/env bash
# WATERCAST 패치 자동 적용 — 설치 폴더를 몰라도 된다. 이 서버의 설치본을 스스로 찾아 앱 묶음(패치)을 올린다.
#
#   ./watercast_patch.sh --check          무엇이 설치돼 있고 무엇을 할지 보기만 한다(아무것도 바꾸지 않는다)
#   ./watercast_patch.sh                  돌고 있는 설치본에 적용 → 확인 → 실패하면 스스로 되돌린다
#                                         설치본이 없고 전체 패키지가 있으면(tar.gz 그대로여도 된다) 그것을 풀어 이 패치를 넣은 채 처음 설치한다
#   ./watercast_patch.sh --dir <폴더>     설치 폴더를 직접 지정(멈춰 있는 설치본, 여러 개 가운데 하나)
#   ./watercast_patch.sh --all            돌고 있는 설치본이 여러 개일 때 전부
#   ./watercast_patch.sh --install        처음 설치를 하라고 못박는다(멈춰 있는 옛 설치본이 있어도 그것은 두고 새로 설치)
#        [--package <watercast-…tar.gz>] [--to <풀 폴더>] [--name <컨테이너 이름>] [--api-port N] [--ui-port N] [--pipe-port N]
#   --bundle <앱 묶음>     기본은 이 스크립트 옆(또는 옆의 app/)에서 번호가 가장 높은 watercast-app-*.tar.gz
#   --search-root <폴더>   설치본·패키지를 찾아볼 폴더(여러 번 줄 수 있다). 기본은 /home /opt /srv /data /mnt 등
#   --no-followup          적용 뒤 후속(설치본에 없는 내장 수위 지점 넣기)을 하지 않고 명령만 알려 준다
#   --no-rollback          실패해도 되돌리지 않고 그대로 둔다(원인 조사용)
#
# 설치본 찾기: ① docker 컨테이너 가운데 /app 에 <폴더>/app/current 를 붙여 돌고 있는 것 ② 없으면 폴더를 뒤져 update_app.sh 가 있는 곳.
# 바꾸는 것: 설치 폴더의 app/current(앱 코드. 이전 것은 app/prev), 설치 폴더의 스크립트·문서 가운데 달라진 것(이전 것은 logs/patch_<시각>/).
# 그대로 두는 것: .env, backend/data(올린 자료·학습 모델·잡 기록), data(영상·탐지 산출), docker 이미지, 포트, 컨테이너 이름.
#   .env 와 다른 값으로 돌고 있는 설치본(기동할 때 환경으로 준 포트 등)은 지금 돌고 있는 값을 그대로 유지한다.
# 종료 코드: 0 적용됨(이미 적용돼 있어도 0) · 1 실패(되돌림) · 2 할 일을 정하지 못함(설치본 없음·여러 개·멈춰 있음) · 3 준비 부족(docker·묶음·권한).
# 기록: 끝나면(성공·실패 모두) 화면 내용·설치 기록·docker·서버 상태를 묶은 파일 하나(watercast_patch_report_<시각>.txt)를 패치 파일 옆에 남긴다.
#   안 되면 그 파일 하나를 보내면 된다. 키·비밀번호 값은 적지 않는다. 접속이 끊겨도 작업은 끝까지 간다.
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TS="$(date +%Y%m%d_%H%M%S)"

log()  { printf '\033[1;34m[patch %s]\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
ok()   { printf '\033[1;32m  ✔\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m  !\033[0m %s\n' "$*"; }
bad()  { printf '\033[1;31m  ✘ %s\033[0m\n' "$*"; }
die()  { local code="$1"; shift; bad "$*"; exit "$code"; }

MODE=apply; ALL=0; BUNDLE=""; FOLLOWUP=1; ROLLBACK=1; PKG=""; TO=""; I_NAME=""; I_API=""; I_UI=""; I_PIPE=""
DIRS=(); SEARCH_ROOTS=()
ARGS_TXT=""; [ $# -gt 0 ] && ARGS_TXT=$(printf '%q ' "$@")
KEEP_TXT=""   # 이름·포트 말고 받은 옵션 — 다시 실행할 한 줄을 알려 줄 때 그대로 붙인다
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --install) MODE=install ;;
    --all) ALL=1; KEEP_TXT+="--all " ;;
    --no-followup) FOLLOWUP=0; KEEP_TXT+="--no-followup " ;;
    --no-rollback) ROLLBACK=0; KEEP_TXT+="--no-rollback " ;;
    --dir|--bundle|--package|--to|--name|--api-port|--ui-port|--pipe-port|--search-root)
      [ $# -ge 2 ] || die 3 "$1 뒤에 값이 필요합니다 (--help)"
      case "$1" in
        --dir) DIRS+=("$2") ;; --bundle) BUNDLE="$2" ;; --package) PKG="$2" ;; --to) TO="$2" ;; --name) I_NAME="$2" ;;
        --api-port) I_API="$2" ;; --ui-port) I_UI="$2" ;; --pipe-port) I_PIPE="$2" ;; --search-root) SEARCH_ROOTS+=("$2") ;;
      esac
      case "$1" in
        --name) ;;
        --api-port|--ui-port|--pipe-port) [[ "$2" =~ ^[0-9]+$ ]] || die 3 "$1 뒤에는 포트 번호가 와야 합니다: $2" ;;
        *) KEEP_TXT+="$1 $(printf '%q' "$2") " ;;
      esac; shift ;;
    -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
    *) die 3 "알 수 없는 인자: $1 (--help)" ;;
  esac; shift
done

CMD="${WATERCAST_PATCH_CMD:-$0}"   # 안내 문구에 찍을 실행 명령(.run 한 파일로 실행했으면 그 명령)
START=$(date +%s)
LOGF="$SELF/watercast_patch_$TS.log"
( : > "$LOGF" ) 2>/dev/null || LOGF="${TMPDIR:-/tmp}/watercast_patch_$TS.log"
# 보낼 파일(진단 묶음)은 받은 패치 파일 옆에 둔다 — 거기에 못 쓰면 기록 파일 옆
REPORT_DIR="${WATERCAST_PATCH_HOME:-$SELF}"; { [ -d "$REPORT_DIR" ] && [ -w "$REPORT_DIR" ]; } || REPORT_DIR="$(dirname "$LOGF")"
REPORT="$REPORT_DIR/watercast_patch_report_$TS.txt"
N=0; ROOT=(); CNAME=(); UNPACKED=(); TARS=(); DIAG_ROOTS=(); HB_PID=""; BUNDLE_NAME=""; NEW_BUILD=""; NEW_GIT=""; NEW_IMAGE=""
exec 3>&1 4>&2
# 화면이 끊겨도(접속 끊김·파이프 닫힘) 기록 파일에는 끝까지 쓴다 — 옛 tee 에는 이 옵션이 없어 있는지 보고 쓴다
TEE_OPT=(); tee --output-error=warn /dev/null </dev/null >/dev/null 2>&1 && TEE_OPT=(--output-error=warn)
exec > >(trap '' HUP INT TERM PIPE; exec tee ${TEE_OPT[@]+"${TEE_OPT[@]}"} -a "$LOGF") 2>&1
TEE_PID="${!:-}"

# ── 진단 묶음(보낼 파일 하나) ──────────────────────────────────────────────────
# 실행이 어떻게 끝나든 화면 내용·설치 기록·docker·서버 상태를 한 파일에 모은다. 이 서버를 볼 수 없는 사람이 그 파일만 보고
# 원인을 찾게 하려는 것이다. 키·비밀번호·토큰 값은 적지 않는다(.env 는 있음/없음만, 나머지 글은 mask 로 가린다).
mask() {
  sed -E -e 's/\x1b\[[0-9;]*m//g' \
    -e 's#(://)[^/@[:space:]]+@#\1***@#g' \
    -e 's#/dl/[0-9A-Za-z_-]{12,}/#/dl/***/#g' \
    -e 's/([A-Za-z0-9_]*(key|token|secret|password|passwd|dsn)[A-Za-z0-9_]*=)[^<[:space:]&"][^[:space:]&"]*/\1***/Ig'
}
env_masked() { # env_masked <.env> — 주석·빈 줄은 빼고, 키·비밀번호·토큰은 값이 있는지만
  sed -E -e 's/\r$//' -e '/^[[:space:]]*(#|$)/d' \
    -e 's/^([[:space:]]*[A-Za-z0-9_]*(key|pass|secret|token|dsn|pwd|cred)[A-Za-z0-9_]*[[:space:]]*=)[[:space:]]*$/\1<비어 있음>/I' -e 't' \
    -e 's/^([[:space:]]*[A-Za-z0-9_]*(key|pass|secret|token|dsn|pwd|cred)[A-Za-z0-9_]*[[:space:]]*=).*$/\1<값 있음 — 가림>/I' "$1" 2>/dev/null
}
ev() { sed -n "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*//p" "$1/.env" 2>/dev/null | head -1 | sed -E "s/[[:space:]]+#.*$//; s/^[\"']//; s/[\"'][[:space:]]*$//"; }
sec()  { printf '\n━━━━ %s ━━━━\n' "$*"; }
runc() { # runc <명령…> — 명령과 결과를 찍는다(20초 넘으면 끊는다)
  local rc; printf '$ %s\n' "$*"; timeout 20 "$@" 2>&1 | head -n 300; rc=${PIPESTATUS[0]}
  [ "$rc" = "0" ] || printf '(종료 코드 %s)\n' "$rc"
}
listen_ports() { python3 - <<'PY' 2>/dev/null
ports = set()
for path in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        with open(path) as fh:
            next(fh)
            for ln in fh:
                f = ln.split()
                if len(f) > 3 and f[3] == "0A":
                    ports.add(int(f[1].rsplit(":", 1)[1], 16))
    except (OSError, ValueError, StopIteration):
        pass
print(" ".join(str(p) for p in sorted(ports)))
PY
}
last_error() { grep -a '✘' "$LOGF" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g; s/^[[:space:]]*✘[[:space:]]*//'; }
result_text() { # result_text <종료 코드>
  case "$1" in
    0) if [ "$MODE" = "check" ]; then echo "보기만 했습니다(바꾼 것 없음)"; else echo "성공"; fi ;;
    2) echo "멈춤 — 사람이 정해 줘야 합니다(종료 코드 2, 바꾼 것 없음)" ;;
    3) echo "멈춤 — 준비 부족(종료 코드 3)" ;;
    130) echo "중단됨(Ctrl-C)" ;;
    143) echo "중단됨(종료 신호)" ;;
    *) echo "실패(종료 코드 $1)" ;;
  esac
}
diag_root() { # diag_root <설치 폴더> [<컨테이너 이름>] — 한 설치 폴더의 상태·기록
  local r="$1" c="${2:-}" f n p
  sec "설치 폴더 $r"
  [ -d "$r" ] || { echo "(폴더 없음 — 풀기 전에 멈췄습니다)"; return 0; }
  echo "소유자 $(stat -c '%U:%G · 권한 %a' "$r" 2>/dev/null) · 디스크 여유 $(df -Ph "$r" 2>/dev/null | awk 'NR==2{print $4 " (" $6 ")"}')"
  runc ls -la "$r"
  runc ls -la "$r/app"
  for f in app/current/VERSION.json app/prev/VERSION.json; do [ -f "$r/$f" ] && { echo "-- $f"; cat "$r/$f"; echo; }; done
  if [ -f "$r/.env" ]; then echo "-- .env (주석 빼고, 키·비밀번호는 값이 있는지만)"; env_masked "$r/.env"; else echo "-- .env 없음"; fi
  [ -n "$c" ] || c=$(ev "$r" WATERCAST_NAME); c="${c:-watercast}"
  p=""
  for n in "$c" "$c-pipeline"; do
    docker inspect "$n" >/dev/null 2>&1 || { echo "-- 컨테이너 $n: 없음"; continue; }
    echo "-- 컨테이너 $n"
    docker inspect -f '상태 {{.State.Status}} · 종료 코드 {{.State.ExitCode}} · 메모리 부족 종료 {{.State.OOMKilled}} · 재시작 {{.RestartCount}}회 · 시작 {{.State.StartedAt}} · 끝 {{.State.FinishedAt}} · 오류 "{{.State.Error}}" · 이미지 {{.Config.Image}}' "$n" 2>&1
    docker inspect -f '{{range .Mounts}}   붙임 {{.Source}} → {{.Destination}}{{println}}{{end}}' "$n" 2>&1
    timeout 20 docker port "$n" 2>&1 | sed 's/^/   포트 /'
    [ -n "$p" ] || p=$(docker inspect -f '{{with index .HostConfig.PortBindings "8000/tcp"}}{{(index . 0).HostPort}}{{end}}' "$n" 2>/dev/null || true)
    echo "-- 컨테이너 $n 로그 끝 150줄"; timeout 20 docker logs --tail 150 "$n" 2>&1
  done
  [ -n "$p" ] || p=$(ev "$r" WATERCAST_API_PORT)
  echo "-- http://127.0.0.1:${p:-18000}/api/v1/health"; curl -sS --max-time 5 "http://127.0.0.1:${p:-18000}/api/v1/health" 2>&1 | head -c 1500; echo
  for f in install update_app postcheck start; do
    n=$(ls -t "$r"/logs/${f}_* 2>/dev/null | head -1)
    [ -n "$n" ] && { echo "-- $n (끝 250줄)"; tail -n 250 "$n" 2>&1; }
  done
  echo "-- logs/ 최근 15개"; ls -lt "$r/logs" 2>/dev/null | head -16
}
write_report() { # write_report <종료 코드> <걸린 초>
  local rc="$1" el="$2" i r dr seen="|"
  {
    echo "WATERCAST 패치 도구 진단 묶음 — 안 되면 이 파일 하나를 그대로 보내 주세요(키·비밀번호 값은 가려져 있습니다)"
    echo "결과       : $(result_text "$rc") · $((el/60))분 $((el%60))초"
    [ "$rc" = "0" ] || echo "마지막 오류: $(last_error)"
    echo "실행       : $CMD $ARGS_TXT"
    echo "시각       : $TS 시작 · $(date +%Y%m%d_%H%M%S) 끝 ($(date +%Z))"
    echo "서버·계정  : $(hostname 2>/dev/null) · $(id -un 2>/dev/null)(uid $(id -u), 그룹 $(id -nG 2>/dev/null | tr ' ' ','))${SUDO_USER:+ · sudo 를 부른 계정 $SUDO_USER}"
    echo "패치       : ${BUNDLE_NAME:-?} (build ${NEW_BUILD:-?}, git ${NEW_GIT:-?}, 런타임 이미지 ${NEW_IMAGE:-?})"
    echo "도구 위치  : $SELF"
    sec "1. 화면에 찍힌 내용 전부"
    cat "$LOGF" 2>/dev/null
    sec "2. 서버"
    runc uname -srm
    grep -h '^PRETTY_NAME=' /etc/os-release 2>/dev/null
    echo "bash $BASH_VERSION · CPU $(nproc 2>/dev/null)개 · $(uptime 2>/dev/null | sed 's/^ *//')"
    command -v getenforce >/dev/null 2>&1 && echo "SELinux: $(getenforce 2>/dev/null)"
    runc free -h
    runc df -hP -x tmpfs -x devtmpfs -x squashfs -x overlay
    echo "열려 있는 TCP 포트: $(listen_ports)"
    sec "3. docker"
    runc docker version --format 'client {{.Client.Version}} · server {{.Server.Version}}'
    runc docker compose version
    runc docker info --format '저장 위치 {{.DockerRootDir}} · 드라이버 {{.Driver}} · 기본 런타임 {{.DefaultRuntime}} · 런타임{{range $k, $v := .Runtimes}} {{$k}}{{end}} · 컨테이너 {{.Containers}}개(돌고 있음 {{.ContainersRunning}}) · 이미지 {{.Images}}개'
    dr=$(timeout 20 docker info --format '{{.DockerRootDir}}' 2>/dev/null || true); [ -n "$dr" ] && runc df -hP "$dr"
    echo '$ docker images (watercast·wbms 만)'
    timeout 20 docker images --format '{{.Repository}}:{{.Tag}}  {{.ID}}  {{.Size}}  {{.CreatedSince}}' 2>&1 | grep -Ei 'watercast|wbms' || echo "(없음)"
    runc docker ps -a --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
    sec "4. GPU"
    if command -v nvidia-smi >/dev/null 2>&1; then runc nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv,noheader
    else echo "nvidia-smi 없음(GPU 가 없어도 탐지는 CPU 로 됩니다)"; fi
    sec "5. 찾은 전체 패키지"
    for r in ${UNPACKED[@]+"${UNPACKED[@]}"}; do echo "풀어 둔 폴더: $r"; done
    for r in ${TARS[@]+"${TARS[@]}"}; do ls -la "$r" 2>&1; [ -f "$r.sha256" ] && echo "   옆에 .sha256 있음" || echo "   옆에 .sha256 없음"; done
    [ "${#UNPACKED[@]}" -gt 0 ] || [ "${#TARS[@]}" -gt 0 ] || echo "(찾지 않았거나 없음)"
    if [ -f "$SELF/known_packages.txt" ]; then echo "-- 이 패치 묶음이 아는 전체 패키지(sha256  바이트  이름)"; cat "$SELF/known_packages.txt"; fi
    for ((i = 0; i < N; i++)); do seen="$seen${ROOT[i]}|"; diag_root "${ROOT[i]}" "${CNAME[i]:-}"; done
    for r in ${DIAG_ROOTS[@]+"${DIAG_ROOTS[@]}"}; do
      case "$seen" in *"|$r|"*) continue ;; esac
      seen="$seen$r|"; diag_root "$r" ""
    done
  } 2>&1 | mask > "$REPORT"
}
# 오래 걸리는 단계(체크섬·풀기·설치)에서 멈춘 게 아님을 알린다 — 기록에도 남아 어디까지 갔는지 보인다
hb_start() { # hb_start <간격 초> <문구> [<크기를 볼 폴더>]
  local every="$1" msg="$2" dir="${3:-}" t0; t0=$(date +%s)
  ( s=""; trap 'kill "$s" 2>/dev/null; exit 0' TERM
    while :; do
      sleep "$every" & s=$!; wait "$s"
      el=$(( $(date +%s) - t0 ))
      if [ -n "$dir" ] && [ -d "$dir" ]; then printf '      … %s %d분 %02d초째 (지금까지 %s)\n' "$msg" $((el/60)) $((el%60)) "$(du -sh "$dir" 2>/dev/null | cut -f1)"
      else printf '      … %s %d분 %02d초째\n' "$msg" $((el/60)) $((el%60)); fi
    done ) 3>&- 4>&- &
  HB_PID=$!
}
hb_stop() { if [ -n "${HB_PID:-}" ]; then kill "$HB_PID" 2>/dev/null; wait "$HB_PID" 2>/dev/null; fi; HB_PID=""; return 0; }
finish() { # 끝날 때 한 번(성공·실패·중단 모두): 마무리 줄을 찍고 진단 묶음을 만든다
  local rc=$? el i last
  trap - EXIT; trap '' INT TERM
  hb_stop
  el=$(( $(date +%s) - START ))
  # 화면에 찍던 것이 기록 파일에 다 들어간 뒤에 마무리 줄을 쓰고 진단을 묶는다
  exec 1>&3 2>&4
  if [ -n "$TEE_PID" ]; then for i in $(seq 50); do kill -0 "$TEE_PID" 2>/dev/null || break; sleep 0.1; done; fi
  { log "끝: $(result_text "$rc") · $((el/60))분 $((el%60))초"
    if [ "$rc" != "0" ]; then last=$(last_error); [ -n "$last" ] && printf '      마지막 오류: %s\n' "$last"; fi
  } 2>&1 | tee ${TEE_OPT[@]+"${TEE_OPT[@]}"} -a "$LOGF"
  write_report "$rc" "$el" 2>/dev/null || true
  if [ -s "$REPORT" ]; then
    if [ "$rc" = "0" ]; then printf '      기록: %s\n' "$REPORT"
    else printf '\033[1;33m      보낼 파일(안 되면 이 파일 하나를 그대로 보내 주세요): %s\033[0m\n' "$REPORT"; fi
  else printf '      기록: %s\n' "$LOGF"; fi 2>&1 | tee ${TEE_OPT[@]+"${TEE_OPT[@]}"} -a "$LOGF"
  exit "$rc"
}
trap '' HUP PIPE                  # 접속이 끊겨도 끝까지 간다(화면에 못 찍어도 기록 파일에는 남는다)
trap 'exit 130' INT; trap 'exit 143' TERM
trap finish EXIT

# ── 준비: 도구·docker·앱 묶음 ──────────────────────────────────────────────────
for c in docker curl python3 tar sha256sum; do command -v "$c" >/dev/null 2>&1 || die 3 "$c 이(가) 필요합니다"; done
if ! DOCKER_ERR=$(docker info 2>&1 >/dev/null); then
  printf '%s\n' "$DOCKER_ERR" | tail -n 3 | sed 's/^/      docker: /'
  case "$DOCKER_ERR" in
    *"ermission denied"*) die 3 "이 계정($(id -un))은 docker 를 쓸 권한이 없습니다 — 아래 한 줄로 다시 실행하세요:  sudo $CMD $ARGS_TXT" ;;
    *) if [ "$(id -u)" = "0" ]; then die 3 "docker 가 떠 있지 않습니다 — systemctl start docker 뒤에 같은 명령을 다시 실행하세요"
       else die 3 "docker 에 닿지 못했습니다 — docker 가 떠 있는지(sudo systemctl start docker) 보고 다시 실행하세요. 권한 문제면:  sudo $CMD $ARGS_TXT"; fi ;;
  esac
fi
docker compose version >/dev/null 2>&1 || die 3 "docker compose v2 가 필요합니다(docker compose version)"

if [ -n "$BUNDLE" ]; then
  [ -f "$BUNDLE" ] || die 3 "앱 묶음이 없습니다: $BUNDLE"
  BUNDLE="$(cd "$(dirname "$BUNDLE")" && pwd)/$(basename "$BUNDLE")"
else
  BUNDLE=$( { ls "$SELF"/watercast-app-*.tar.gz "$SELF"/app/watercast-app-*.tar.gz 2>/dev/null || true; } | awk -F/ '{print $NF "\t" $0}' | sort | tail -1 | cut -f2- )
  [ -n "$BUNDLE" ] || die 3 "앱 묶음(watercast-app-*.tar.gz)이 이 스크립트 옆에 없습니다 — 같은 폴더에 두거나 --bundle 로 주세요"
fi
BUNDLE_NAME="$(basename "$BUNDLE")"
if [ -f "$BUNDLE.sha256" ]; then
  ( cd "$(dirname "$BUNDLE")" && LC_ALL=C sha256sum -c "$BUNDLE_NAME.sha256" >/dev/null 2>&1 ) \
    || die 3 "앱 묶음 체크섬이 맞지 않습니다 — 전송 중에 깨졌습니다. 다시 받으세요: $BUNDLE"
else
  gzip -t "$BUNDLE" 2>/dev/null || die 3 "앱 묶음이 깨졌습니다(압축 검사 실패): $BUNDLE"
  warn "$BUNDLE_NAME.sha256 이 없어 압축 검사만 했습니다"
fi
META=$(python3 - "$BUNDLE" <<'PY' 2>/dev/null || true
import json, sys, tarfile
with tarfile.open(sys.argv[1]) as t:
    for m in t:
        if m.name.endswith("/VERSION.json") and m.name.count("/") == 1:
            d = json.load(t.extractfile(m))
            print("|".join(str(d.get(k, "")) for k in ("build", "git", "runtime_image", "version"))); break
PY
)
IFS='|' read -r NEW_BUILD NEW_GIT NEW_IMAGE NEW_VER <<<"$META"
[[ "${NEW_BUILD:-}" =~ ^[0-9]{14}$ ]] || die 3 "앱 묶음에서 build 번호를 읽지 못했습니다(VERSION.json): $BUNDLE"
log "WATERCAST 패치 도구 — 앱 묶음 $BUNDLE_NAME (build $NEW_BUILD, git ${NEW_GIT:-?}, 런타임 이미지 ${NEW_IMAGE:-?})"
ok "앱 묶음 체크섬 일치 · 기록 $LOGF"

# ── 설치본 찾기 ────────────────────────────────────────────────────────────────
N=0; ROOT=(); REAL=(); CNAME=(); CSTATE=(); PROJ=(); CFGS=(); declare -A IDX=()
UNPACKED=(); TARS=(); SEARCH_NOTE=""
is_pkg_root() { [ -f "$1/update_app.sh" ] && [ -f "$1/common.sh" ] && [ -f "$1/docker-compose.yml" ] && [ -d "$1/app" ]; }
has_app()     { [ -f "$1/app/current/VERSION.json" ]; }
realdir()     { ( cd "$1" 2>/dev/null && pwd -P ); }
add_root() { # add_root <폴더> — 설치본이면 목록에 넣는다(같은 폴더는 한 번만)
  local p="${1%/}" r
  r=$(realdir "$p") || return 1
  is_pkg_root "$p" && has_app "$p" || return 1
  if [ -z "${IDX[$r]:-}" ]; then IDX[$r]=$N; ROOT[N]="$p"; REAL[N]="$r"; CNAME[N]=""; CSTATE[N]=""; PROJ[N]=""; CFGS[N]=""; N=$((N+1)); fi
}
scan_containers() {
  local id line name state svc src wdir proj cfgs root i
  for id in $(docker ps -aq 2>/dev/null); do
    line=$(docker inspect -f '{{.Name}}|{{.State.Status}}|{{index .Config.Labels "com.docker.compose.service"}}|{{range .Mounts}}{{if eq .Destination "/app"}}{{.Source}}{{end}}{{end}}|{{index .Config.Labels "com.docker.compose.project.working_dir"}}|{{index .Config.Labels "com.docker.compose.project"}}|{{index .Config.Labels "com.docker.compose.project.config_files"}}' "$id" 2>/dev/null) || continue
    IFS='|' read -r name state svc src wdir proj cfgs <<<"$line"
    case "$src" in */app/current) ;; *) continue ;; esac
    # compose 를 실행한 폴더(라벨)를 그대로 쓴다 — 심볼릭 링크 경로로 설치했으면 그 경로여야 같은 compose 프로젝트로 잡힌다
    if [ -n "$wdir" ] && is_pkg_root "$wdir" && [ "$(realdir "$wdir/app/current")" = "$(realdir "$src")" ]; then root="$wdir"; else root="${src%/app/current}"; fi
    add_root "$root" || continue
    [ "$svc" = "pipeline-ui" ] && continue
    i=${IDX[$(realdir "$root")]}
    if [ -z "${CNAME[i]}" ] || [ "$state" = "running" ]; then CNAME[i]="${name#/}"; CSTATE[i]="$state"; PROJ[i]="$proj"; CFGS[i]="$cfgs"; fi
  done
}
search_fs() { # 폴더를 뒤져 ① 컨테이너가 없는(멈춘) 설치본 ② 풀어만 둔 패키지 ③ 전체 패키지 tar 를 찾는다
  local roots=() r f d out rc
  if [ ${#SEARCH_ROOTS[@]} -gt 0 ]; then roots=("${SEARCH_ROOTS[@]}"); else
    for r in "$HOME" /home /opt /srv /data /data1 /data2 /mnt /media /usr/local /var/opt /app /apps /work /workspace /storage /nas /disk1 /disk2 /tmp /var/tmp "$(dirname "$SELF")"; do
      [ -d "$r" ] && roots+=("$r"); done
  fi
  [ ${#roots[@]} -gt 0 ] || return 0
  out=$(mktemp "${TMPDIR:-/tmp}/wc_patch_find.XXXXXX")
  timeout 150 find "${roots[@]}" -maxdepth 7 \
    \( -fstype nfs -o -fstype nfs4 -o -fstype cifs -o -fstype smb3 -o -fstype fuse.sshfs -o -fstype proc -o -fstype sysfs \) -prune -o \
    \( -name proc -o -name sys -o -name dev -o -name run -o -name snap -o -name node_modules -o -name .git -o -name overlay2 \
       -o -name .cache -o -name site-packages -o -name __pycache__ -o -name 'lost+found' -o -name .venv -o -name venv \) -prune \
    -o -type f \( -name update_app.sh -o -name 'watercast-[0-9]*.tar.gz' \) -print 2>/dev/null | sort -u > "$out"; rc=${PIPESTATUS[0]}
  [ "$rc" = "124" ] && SEARCH_NOTE="폴더 찾기를 150초에서 멈췄습니다 — 못 찾았으면 --dir <설치 폴더> 나 --search-root <폴더> 로 알려 주세요"
  while IFS= read -r f; do
    case "$(basename "$f")" in
      update_app.sh) d=$(dirname "$f")
        if add_root "$d"; then :; elif is_pkg_root "$d" && [ -d "$d/images" ]; then UNPACKED+=("$d"); fi ;;
      *-lite.tar.gz) ;;
      *) TARS+=("$f") ;;
    esac
  done < "$out"
  rm -f "$out"
  # 받은 파일 옆과 지금 폴더는 파일시스템 종류와 상관없이 직접 본다(전체 패키지를 NAS 에 둔 경우 — 위 find 는 NAS 를 건너뛴다)
  for d in "${WATERCAST_PATCH_HOME:-}" "$PWD"; do
    [ -n "$d" ] && [ -d "$d" ] || continue
    for f in "$d"/watercast-[0-9]*.tar.gz; do
      [ -f "$f" ] || continue
      case "$f" in *-lite.tar.gz) continue ;; esac
      case "|$(IFS='|'; echo "${TARS[*]-}")|" in *"|$f|"*) ;; *) TARS+=("$f") ;; esac
    done
  done
}

# ── 설치본 상태 읽기 ───────────────────────────────────────────────────────────
envval() { # envval <설치 폴더> <KEY> — .env 의 값(없으면 빈 문자열). 주석·따옴표 처리는 설치 스크립트와 같다
  python3 - "$1/.env" "$2" <<'PY' 2>/dev/null || true
import re, sys
val = None
try:
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$", line.rstrip("\r\n"))
        if not m or m.group(1) != sys.argv[2] or val is not None:
            continue
        v = m.group(2).strip()
        q = re.match(r'^"(.*)"\s*(#.*)?$', v) or re.match(r"^'(.*)'\s*(#.*)?$", v)
        val = q.group(1) if q else re.split(r"\s#", v, maxsplit=1)[0].strip()
except OSError:
    pass
print(val or "")
PY
}
jget()      { python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2], ""))' "$1" "$2" 2>/dev/null || true; }
build_of()  { local b; b=$(jget "$1/app/current/VERSION.json" build); echo "${b:--}"; }
live_port() { docker inspect -f "{{with index .HostConfig.PortBindings \"$2\"}}{{(index . 0).HostPort}}{{end}}" "$1" 2>/dev/null || true; }
live_env()  { docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" 2>/dev/null | sed -n "s/^$2=//p" | head -1; }
api_of() { # api_of <번호> — 이 설치본의 API 주소(돌고 있으면 실제로 열린 포트, 아니면 .env)
  local p=""; [ -n "${CNAME[$1]}" ] && p=$(live_port "${CNAME[$1]}" 8000/tcp)
  [ -n "$p" ] || p=$(envval "${ROOT[$1]}" WATERCAST_API_PORT)
  echo "http://127.0.0.1:${p:-18000}"
}
served_build() { curl -fsS --max-time 5 "$1/api/v1/health" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print(((d.get("build") or {}).get("build")) or "-")' 2>/dev/null || echo "-"; }
api_ok()       { curl -fsS --max-time 5 "$1/api/v1/health" 2>/dev/null | grep -Eq '"status": *"ok"'; }
is_older()     { [[ "$1" =~ ^[0-9]{14}$ ]] || return 0; [ "$1" -lt "$NEW_BUILD" ]; }   # build 를 못 읽은 설치본은 옛 판으로 본다

# 지금 돌고 있는 컨테이너의 값이 .env 로 다시 만들 때의 값과 다르면 그 값을 환경으로 넘겨 그대로 유지한다
OVR=(); OVR_KEYS=""
build_overrides() { # build_overrides <번호>
  OVR=(); OVR_KEYS=""
  local root="${ROOT[$1]}" c="${CNAME[$1]}" v e def nets
  [ -n "$c" ] || return 0
  keep() { if [ "$2" != "$3" ]; then OVR+=("$1=$2"); OVR_KEYS="$OVR_KEYS $1"; fi; }
  [ -n "${PROJ[$1]}" ] && OVR+=("COMPOSE_PROJECT_NAME=${PROJ[$1]}")
  e=$(envval "$root" WATERCAST_NAME); keep WATERCAST_NAME "$c" "${e:-watercast}"
  def=$(sed -n 's/.*\${WATERCAST_IMAGE:-\([^}]*\)}.*/\1/p' "$root/docker-compose.yml" | head -1)
  v=$(docker inspect -f '{{.Config.Image}}' "$c" 2>/dev/null || true); e=$(envval "$root" WATERCAST_IMAGE)
  [ -n "$v" ] && keep WATERCAST_IMAGE "$v" "${e:-${def:-watercast-runtime:0.2.0}}"
  v=$(live_port "$c" 8000/tcp); e=$(envval "$root" WATERCAST_API_PORT); [ -n "$v" ] && keep WATERCAST_API_PORT "$v" "${e:-18000}"
  v=$(live_port "$c" 8501/tcp); e=$(envval "$root" WATERCAST_UI_PORT);  [ -n "$v" ] && keep WATERCAST_UI_PORT "$v" "${e:-8501}"
  e=$(envval "$root" COMPOSE_PROFILES)
  if docker inspect "$c-pipeline" >/dev/null 2>&1; then
    case ",$e," in *,demo,*) ;; *) OVR+=("COMPOSE_PROFILES=demo"); OVR_KEYS="$OVR_KEYS COMPOSE_PROFILES" ;; esac
    v=$(live_port "$c-pipeline" 8501/tcp); e=$(envval "$root" WATERCAST_PIPE_PORT); [ -n "$v" ] && keep WATERCAST_PIPE_PORT "$v" "${e:-8502}"
  else
    case ",$e," in *,demo,*) OVR+=("COMPOSE_PROFILES="); OVR_KEYS="$OVR_KEYS COMPOSE_PROFILES" ;; esac
  fi
  v=$(live_env "$c" BACKEND_HOST_ROOT); e=$(envval "$root" HOST_ROOT); [ -n "$v" ] && keep HOST_ROOT "$v" "${e:-$root}"
  v=$(live_env "$c" BACKEND_RUN_AS);    e=$(envval "$root" RUN_AS);    [ -n "$v" ] && keep RUN_AS "$v" "${e:-1000:1000}"
  v=$(live_env "$c" BACKEND_WBMS_GPU);  e=$(envval "$root" WBMS_GPU);  [ -n "$v" ] && keep WBMS_GPU "$v" "${e:-auto}"
  v=$(live_env "$c" BACKEND_LIAISON_LOG_URL);     e=$(envval "$root" BACKEND_LIAISON_LOG_URL);     keep BACKEND_LIAISON_LOG_URL "$v" "$e"
  v=$(live_env "$c" BACKEND_LIAISON_SYSTEM_CODE); e=$(envval "$root" BACKEND_LIAISON_SYSTEM_CODE); [ -n "$v" ] && keep BACKEND_LIAISON_SYSTEM_CODE "$v" "${e:-SC000000}"
  v=$(live_env "$c" BACKEND_LIAISON_ALGM_ID);     e=$(envval "$root" BACKEND_LIAISON_ALGM_ID);     [ -n "$v" ] && keep BACKEND_LIAISON_ALGM_ID "$v" "${e:-AG000000}"
  v=$(live_env "$c" KMA_API_KEY);                 e=$(envval "$root" KMA_API_KEY);                 keep KMA_API_KEY "$v" "$e"
  e=$(envval "$root" WITH_SMSS_NET)
  case "${CFGS[$1]}" in
    *docker-compose.smss-net.yml*)
      keep WITH_SMSS_NET 1 "${e:-0}"
      nets=$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{println $k}}{{end}}' "$c" 2>/dev/null | grep -v '_default$' | head -1)
      e=$(envval "$root" SMSS_NET); [ -n "$nets" ] && keep SMSS_NET "$nets" "${e:-smss-net}" ;;
    *) keep WITH_SMSS_NET 0 "${e:-0}" ;;
  esac
  return 0
}
in_root() { # in_root <설치 폴더> <명령…> — 설치 폴더에서, 지금 돌고 있는 값을 유지한 채 실행
  local d="$1"; shift
  ( cd "$d" || exit 1
    for kv in ${OVR[@]+"${OVR[@]}"}; do export "$kv"; done   # 값이 프로세스 목록에 보이지 않게 env 인자로 주지 않는다
    "$@" ) 3>&- 4>&-   # 3·4 는 이 도구만 쓴다 — 뒤에 남는 프로세스가 붙들고 있으면 화면이 안 닫힌다
}

describe() { # describe <번호> — 한 설치본의 상태를 찍는다
  local i="$1" root="${ROOT[$1]}" api cur sv state
  api=$(api_of "$i"); cur=$(build_of "$root"); sv=$(served_build "$api")
  case "${CSTATE[i]}" in running) state="돌고 있음(컨테이너 ${CNAME[i]})" ;; "") state="멈춰 있음(컨테이너 없음)" ;; *) state="멈춰 있음(컨테이너 ${CNAME[i]}: ${CSTATE[i]})" ;; esac
  printf '  [%d] %s\n' "$((i+1))" "$root"
  [ "${REAL[i]}" != "$root" ] && printf '      실제 경로 %s\n' "${REAL[i]}"
  printf '      %s · API %s · 설치된 build %s (git %s) · API 가 답하는 build %s\n' "$state" "$api" "$cur" "$(jget "$root/app/current/VERSION.json" git)" "$sv"
  if is_older "$cur"; then printf '      할 일: 패치 적용 (%s → %s)\n' "$cur" "$NEW_BUILD"
  elif [ "$cur" = "$NEW_BUILD" ]; then printf '      할 일: 없음 — 이미 이 패치가 올라가 있습니다\n'
  else printf '      할 일: 없음 — 설치본이 이 패치보다 새 판입니다\n'; fi
}

# ── 적용 전·후 자료 비교 ───────────────────────────────────────────────────────
snapshot() { # snapshot <API> <파일> — 지역별 수위 지점·자료 끝·장면 수를 적어 둔다
  python3 - "$1" "$2" <<'PY' 2>/dev/null || true
import json, sys, urllib.parse, urllib.request
api = sys.argv[1].rstrip("/") + "/api/v1"
def get(path, timeout=60):
    try:
        with urllib.request.urlopen(api + path, timeout=timeout) as r:
            return json.load(r)
    except Exception:
        return None
out = {"health": get("/health", 10), "regions": {}}
reg = get("/regions")
items = reg.get("items") if isinstance(reg, dict) else reg
for it in items or []:
    rid = it.get("id") if isinstance(it, dict) else None
    if not rid:
        continue
    q = urllib.parse.quote(rid)
    st, sc, hr = get("/regions/%s/gauge/stations" % q), get("/regions/%s/satellite/scenes" % q), get("/regions/%s/gauge/hourly" % q)
    out["regions"][rid] = {
        "stations": [{"id": s.get("id"), "end": (s.get("period") or [None, None])[1], "n_days": s.get("n_days")} for s in st if isinstance(s, dict)] if isinstance(st, list) else None,
        "n_scenes": sc.get("n_scenes") if isinstance(sc, dict) else None,
        "n_hourly": hr.get("n_available") if isinstance(hr, dict) else None,
    }
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
}
compare() { # compare <전> <후> — 표를 찍고, 있던 수위 지점이 사라졌으면 1
  python3 - "$1" "$2" <<'PY'
import json, sys
try:
    a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
except Exception as exc:
    print("      (적용 전·후 비교를 하지 못했습니다: %s)" % exc); sys.exit(0)
lost, notes = [], []
print("      %-18s %-14s %-26s %-12s %s" % ("지역", "수위 지점 수", "자료 끝(가장 늦은 날)", "위성 장면 수", "시 자료 지점"))
for rid in sorted(set(a["regions"]) | set(b["regions"])):
    ra, rb = a["regions"].get(rid) or {}, b["regions"].get(rid) or {}
    sa, sb = ra.get("stations") or [], rb.get("stations") or []
    ia, ib = {s["id"] for s in sa}, {s["id"] for s in sb}
    if ra.get("stations") is not None and rb.get("stations") is not None:
        lost += ["%s/%s" % (rid, x) for x in sorted(ia - ib)]
    ea, eb = max([s["end"] for s in sa if s.get("end")] or ["-"]), max([s["end"] for s in sb if s.get("end")] or ["-"])
    if eb < ea: notes.append("%s 자료 끝이 %s → %s" % (rid, ea, eb))
    na, nb = ra.get("n_scenes"), rb.get("n_scenes")
    if isinstance(na, int) and isinstance(nb, int) and nb < na: notes.append("%s 위성 장면 %d → %d" % (rid, na, nb))
    f = lambda x: "-" if x is None else str(x)
    print("      %-18s %-14s %-26s %-12s %s" % (rid, "%d → %d" % (len(sa), len(sb)), "%s → %s" % (ea, eb), "%s → %s" % (f(na), f(nb)), "%s → %s" % (f(ra.get("n_hourly")), f(rb.get("n_hourly")))))
for n in notes: print("      주의: " + n)
if lost:
    print("      사라진 수위 지점: " + ", ".join(lost)); sys.exit(1)
PY
}

# ── 설치 폴더의 스크립트·문서를 묶음과 같은 판으로 맞춘다(이전 것은 보관) ──────
REPLACED=(); ADDED=()
refresh_pkg_files() { # refresh_pkg_files <설치 폴더> <보관 폴더>
  REPLACED=(); ADDED=()
  [ -d "$SELF/pkg" ] || return 0
  local root="$1" bk="$2" f b
  for f in "$SELF"/pkg/*; do
    [ -f "$f" ] || continue; b=$(basename "$f")
    if [ -f "$root/$b" ]; then
      cmp -s "$f" "$root/$b" && continue
      cp -p "$root/$b" "$bk/$b" && REPLACED+=("$b")
    else ADDED+=("$b"); fi
    cp "$f" "$root/$b" && case "$b" in *.sh) chmod +x "$root/$b" ;; esac
  done
  sync_sums "$root" "$bk"
}
sync_sums() { # sync_sums <설치 폴더> <보관 폴더> — 맞춘 파일의 체크섬 줄을 SHA256SUMS 에 맞춰 적는다
  # 설치 폴더의 ./install.sh 는 2/7 단계에서 SHA256SUMS 와 다른 파일이 있으면 멈춘다. 파일을 새 판으로 바꿨으면 목록도 같이 고쳐야
  # 처음 설치(--install)와 나중의 ./install.sh 재실행이 통과한다. 고치기 전 목록은 보관 폴더에 둔다.
  [ -f "$1/SHA256SUMS" ] && [ -w "$1/SHA256SUMS" ] || return 0
  python3 - "$1" "$2" "$SELF/pkg" <<'PY' || warn "SHA256SUMS 를 맞추지 못했습니다 — 나중에 ./install.sh 를 다시 돌리면 2/7 단계에서 멈출 수 있습니다"
import hashlib, pathlib, shutil, sys
root, bk, pkg = (pathlib.Path(a) for a in sys.argv[1:4])
sums = root / "SHA256SUMS"
lines = sums.read_text(encoding="utf-8").splitlines()
at = {line.split("  ", 1)[1]: i for i, line in enumerate(lines) if "  " in line}
changed = False
for f in sorted(pkg.iterdir()):
    here = root / f.name
    if not f.is_file() or not here.is_file():
        continue
    want = "%s  ./%s" % (hashlib.sha256(here.read_bytes()).hexdigest(), f.name)
    i = at.get("./" + f.name)
    if i is None:
        lines.append(want); changed = True
    elif lines[i] != want:
        lines[i] = want; changed = True
if changed:
    if not (bk / "SHA256SUMS").exists():
        shutil.copy2(sums, bk / "SHA256SUMS")
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}
restore_pkg_files() { # restore_pkg_files <설치 폴더> <보관 폴더>
  local b
  for b in ${REPLACED[@]+"${REPLACED[@]}"}; do cp -p "$2/$b" "$1/$b"; done
  for b in ${ADDED[@]+"${ADDED[@]}"}; do rm -f "$1/$b"; done
  [ -f "$2/SHA256SUMS" ] && cp -p "$2/SHA256SUMS" "$1/SHA256SUMS"
  return 0
}
fix_owner() { # root 로 실행했으면 새로 생긴 파일을 설치 폴더 소유자에게 돌려준다(나중에 그 계정으로 update_app.sh 를 돌릴 수 있게)
  [ "$(id -u)" = "0" ] || return 0
  local root="$1" own; own=$(stat -c '%u:%g' "$root")
  [ "$own" = "0:0" ] && return 0
  chown -R "$own" "$root/app" "$root/logs" 2>/dev/null || true
  local b; for b in ${REPLACED[@]+"${REPLACED[@]}"} ${ADDED[@]+"${ADDED[@]}"}; do chown "$own" "$root/$b" 2>/dev/null || true; done
}

# ── 후속: 묶음에 든 내장 수위 지점 가운데 설치본 목록에 없는 것을 넣는다 ───────
# 자료 갱신을 한 번이라도 돌린 설치본은 수위 자료를 사용자 사본에서 읽어, 앱 묶음에 새로 든 지점이 보이지 않는다.
LEFT=()   # 남은 일(사람이 할 것) 안내
followup_stations() { # followup_stations <설치 폴더> <API>
  local root="$1" api="$2" missing line rid sid code terrain note hourly wamis rc
  missing=$(python3 - "$root/app/current/regions" "$api" <<'PY' 2>/dev/null || true
import json, pathlib, sys, urllib.parse, urllib.request
base, api = pathlib.Path(sys.argv[1]), sys.argv[2].rstrip("/") + "/api/v1"
def get(path):
    try:
        with urllib.request.urlopen(api + path, timeout=60) as r:
            return json.load(r)
    except Exception:
        return None
for f in sorted(base.glob("*/gauge/series.json")):
    rid = f.parent.parent.name
    have = get("/regions/%s/gauge/stations" % urllib.parse.quote(rid))
    if not isinstance(have, list):
        continue
    ids = {s.get("id") for s in have}
    codes = {str(s.get("source_code")) for s in have if s.get("source_code")}
    hr = get("/regions/%s/gauge/hourly" % urllib.parse.quote(rid))
    hourly = 1 if isinstance(hr, dict) and (hr.get("n_available") or 0) > 0 else 0
    try:
        builtin = json.load(open(f, encoding="utf-8")).get("stations") or []
    except Exception:
        continue
    for s in builtin:
        code = str(s.get("source_code") or "")
        if s.get("id") in ids or (code and code in codes):
            continue
        print("\t".join([rid, str(s.get("id")), code if s.get("source") == "WAMIS" else "", str(s.get("terrain") or ""), str(s.get("terrain_note") or "").replace("\t", " "), str(hourly)]))
PY
)
  [ -n "$missing" ] || { ok "묶음에 든 수위 지점이 설치본 목록에 모두 보입니다"; return 0; }
  wamis=0; [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' 'http://www.wamis.go.kr:8080/wamis/openapi/wkw/wl_obsinfo?obscd=3008690&output=json' 2>/dev/null)" = "200" ] && wamis=1
  while IFS=$'\t' read -r rid sid code terrain note hourly; do
    [ -n "$rid" ] || continue
    local args=(python3 app/current/scripts/add_gauge_station.py --region "$rid" --id "$sid" --api "$api")
    if [ "$wamis" = "1" ] && [ -n "$code" ]; then
      args+=(--code "$code"); [ -n "$terrain" ] && args+=(--terrain "$terrain"); [ -n "$note" ] && args+=(--terrain-note "$note")
      [ "$hourly" = "1" ] && args+=(--hourly-init 1800)
    else args+=(--from-file "app/current/regions/$rid/gauge/series.json"); fi
    if [ "$FOLLOWUP" != "1" ] || [ ! -f "$root/app/current/scripts/add_gauge_station.py" ]; then
      LEFT+=("수위 지점 $rid/$sid 넣기:  cd $root && $(printf '%q ' "${args[@]}")"); continue
    fi
    log "후속: 설치본 목록에 없는 수위 지점 $rid/$sid 를 넣습니다$( [ "$wamis" = "1" ] && echo " (WAMIS 에서 어제까지)" || echo " (바깥에 닿지 않아 묶음에 든 자료로, 2024-12-31 까지)")$( [ "$hourly" = "1" ] && [ "$wamis" = "1" ] && echo " · 시 자료 1,800일 포함, 7분쯤 조용합니다")"
    ( cd "$root" && "${args[@]}" ) 3>&- 4>&-; rc=$?
    if [ "$rc" = "0" ]; then ok "수위 지점 $rid/$sid 추가됨"
    else warn "수위 지점 $rid/$sid 넣기가 끝나지 않았습니다(종료 코드 $rc) — 패치는 그대로 유효합니다"; LEFT+=("수위 지점 $rid/$sid 다시 넣기:  cd $root && $(printf '%q ' "${args[@]}")"); fi
  done <<<"$missing"
}
followup_notes() { # followup_notes <설치 폴더> <API> — 자료 최신 상태와 매일 갱신 등록을 알려 준다(바꾸지 않는다)
  local root="$1" api="$2" out cron rc
  if [ -f "$root/app/current/scripts/refresh_feeds.py" ]; then
    out=$( cd "$root" && python3 app/current/scripts/refresh_feeds.py --check --api "$api" 2>&1 ); rc=$?
    log "자료 최신 상태(지역별 자료 끝)"
    echo "$out" | grep -E '^ +(지역 |[a-z0-9_]+ +[0-9]{4}-[0-9]{2}-[0-9]{2})' | sed 's/^/    /'
    [ "$rc" = "0" ] || LEFT+=("자료가 어제까지가 아닌 지역이 있습니다(전망이 자료 마지막 날에서 출발). 바깥에 닿는 서버면:  cd $root && python3 app/current/scripts/refresh_feeds.py")
    cron=$(crontab -l 2>/dev/null | grep -v '^\s*#' | grep 'refresh_feeds.py' || true)
    if [ -z "$cron" ]; then LEFT+=("매일 자료 갱신이 이 계정의 crontab 에 없습니다:  cd $root && python3 app/current/scripts/refresh_feeds.py --print-cron  (찍힌 두 줄을 crontab -e 에)")
    elif ! echo "$cron" | grep -qF -e "$root/" -e "${REAL[$3]}/"; then LEFT+=("crontab 의 자료 갱신 줄이 다른 폴더를 가리킵니다 — 이 설치본용 줄:  cd $root && python3 app/current/scripts/refresh_feeds.py --print-cron")
    else ok "매일 자료 갱신(crontab)이 이 설치본을 가리킵니다"; fi
  fi
}

# ── 한 설치본에 적용 ───────────────────────────────────────────────────────────
patch_one() { # patch_one <번호> — 0 적용됨·이미 적용됨, 1 실패(되돌림), 3 준비 부족
  local i="$1" root="${ROOT[$1]}" api cur bk rc sv was_up=0 img def swapped placed=0
  api=$(api_of "$i"); cur=$(build_of "$root")
  log "설치본 $root (build $cur)"
  build_overrides "$i"
  [ -n "$OVR_KEYS" ] && warn ".env 와 다른 값으로 돌고 있어 지금 값을 그대로 유지합니다:$OVR_KEYS"
  if ! is_older "$cur" && [ "$cur" != "$NEW_BUILD" ]; then ok "설치본(build $cur)이 이 패치(build $NEW_BUILD)보다 새 판입니다 — 건드리지 않습니다"; return 0; fi
  [ -w "$root" ] && [ -w "$root/app" ] || { bad "이 계정($(id -un))으로는 설치 폴더에 쓸 수 없습니다(소유자 $(stat -c '%U' "$root")) — 소유자 계정이나 sudo 로 다시 실행하세요"; return 3; }
  # 런타임 이미지가 같아야 앱 묶음만 바꿔서 된다
  def=$(sed -n 's/.*\${WATERCAST_IMAGE:-\([^}]*\)}.*/\1/p' "$root/docker-compose.yml" | head -1)
  img=""; [ -n "${CNAME[i]}" ] && img=$(docker inspect -f '{{.Config.Image}}' "${CNAME[i]}" 2>/dev/null || true)
  [ -n "$img" ] || img=$(envval "$root" WATERCAST_IMAGE); img="${img:-${def:-watercast-runtime:0.2.0}}"
  if [ -n "$NEW_IMAGE" ] && [ "$NEW_IMAGE" != "$img" ]; then bad "이 묶음은 런타임 이미지 $NEW_IMAGE 용인데 설치본은 $img 입니다 — 앱 묶음만으로는 안 되고 전체 패키지가 필요합니다"; return 3; fi
  docker image inspect "$img" >/dev/null 2>&1 || { bad "런타임 이미지 $img 가 이 서버의 docker 에 없습니다 — 전체 패키지로 ./install.sh 를 먼저 해야 합니다"; return 3; }
  [ "$(df -Pm "$root" | awk 'NR==2{print $4}')" -ge 1024 ] || { bad "설치 폴더의 디스크 여유가 1 GB 보다 적습니다: $(df -Ph "$root" | awk 'NR==2{print $4}')"; return 3; }

  bk="$root/logs/patch_$TS"; mkdir -p "$bk" || { bad "보관 폴더를 만들지 못했습니다: $bk"; return 3; }
  if api_ok "$api"; then was_up=1; snapshot "$api" "$bk/before.json"; else warn "적용 전에 API 가 응답하지 않습니다($api) — 적용하면서 기동합니다"; fi
  refresh_pkg_files "$root" "$bk"
  [ ${#REPLACED[@]} -gt 0 ] && ok "설치 폴더의 스크립트·문서 ${#REPLACED[@]}개를 새 판으로 맞춤(이전 것은 logs/patch_$TS/): ${REPLACED[*]}"

  if [ "$cur" = "$NEW_BUILD" ]; then
    ok "이미 이 패치가 올라가 있습니다 (build $NEW_BUILD)"
    sv=$(served_build "$api")
    if [ "$was_up" = "1" ] && [ "$sv" != "$NEW_BUILD" ]; then warn "API 는 build $sv 로 답합니다 — 재기동이 필요합니다: cd $root && ./start.sh"; fi
    if [ "$was_up" = "0" ]; then
      log "서비스가 내려가 있어 올립니다: ./start.sh"
      in_root "$root" ./start.sh || true
      api=$(api_of "$i")
      if api_ok "$api"; then ok "기동됨 (API 가 답하는 build $(served_build "$api"))"
      else bad "기동하지 못했습니다 — cd $root && ./status.sh"; restore_pkg_files "$root" "$bk"; fix_owner "$root"; return 1; fi
    fi
  else
    placed=0; [ -e "$root/app/$BUNDLE_NAME" ] || placed=1
    cp "$BUNDLE" "$root/app/$BUNDLE_NAME" && { [ ! -f "$BUNDLE.sha256" ] || cp "$BUNDLE.sha256" "$root/app/$BUNDLE_NAME.sha256"; } || { bad "앱 묶음을 app/ 에 복사하지 못했습니다"; restore_pkg_files "$root" "$bk"; return 3; }
    log "적용: ./update_app.sh app/$BUNDLE_NAME  (적재 → 재기동 → 스모크 18개)"
    in_root "$root" ./update_app.sh "app/$BUNDLE_NAME"; rc=$?
    sv=$(served_build "$api")
    if [ "$rc" = "0" ] && [ "$sv" != "$NEW_BUILD" ]; then bad "적용 뒤 API 가 build $sv 로 답합니다(기대 $NEW_BUILD)"; rc=1; fi
    if [ "$rc" = "0" ] && [ "$was_up" = "1" ]; then
      snapshot "$api" "$bk/after.json"
      log "적용 전 → 후 (자료는 그대로여야 한다)"
      compare "$bk/before.json" "$bk/after.json" || { bad "적용 전에 있던 수위 지점이 보이지 않습니다"; rc=1; }
    fi
    if [ "$rc" != "0" ]; then
      bad "패치 적용 실패 (설치본 $root)"
      if [ "$ROLLBACK" != "1" ]; then warn "--no-rollback 이라 그대로 둡니다. 되돌리기: cd $root && ./update_app.sh --rollback --no-smoke"; fix_owner "$root"; return 1; fi
      swapped=0; [ "$(build_of "$root")" = "$NEW_BUILD" ] && [ "$(jget "$root/app/prev/VERSION.json" build)" = "$cur" ] && swapped=1
      if [ "$swapped" = "1" ]; then
        log "되돌리기: 이전 build $cur 로"; in_root "$root" ./update_app.sh --rollback --no-smoke || true
        # 되돌린 뒤 app/prev 는 실패한 판이다 — 이름을 바꿔 둬서 나중의 ./update_app.sh --rollback 이 그 판으로 가지 않게 한다
        if [ "$(build_of "$root")" = "$cur" ] && [ "$(jget "$root/app/prev/VERSION.json" build)" = "$NEW_BUILD" ]; then
          rm -rf "$root/app/failed_$NEW_BUILD" 2>/dev/null; mv "$root/app/prev" "$root/app/failed_$NEW_BUILD" 2>/dev/null || true
        fi
      elif [ "$was_up" = "1" ] && ! api_ok "$api"; then log "앱 묶음은 바뀌지 않았습니다 — 서비스를 다시 올립니다"; in_root "$root" ./start.sh || true; fi
      restore_pkg_files "$root" "$bk"
      # 실패한 묶음 파일은 app/ 에서 치운다 — 남겨 두면 나중에 ./install.sh 가 번호가 가장 높은 이 묶음을 다시 올린다
      [ "$placed" = "1" ] && rm -f "$root/app/$BUNDLE_NAME" "$root/app/$BUNDLE_NAME.sha256"
      fix_owner "$root"
      sv=$(served_build "$api")
      if [ "$(build_of "$root")" = "$cur" ] && { [ "$was_up" = "0" ] || [ "$sv" = "$cur" ] || { [ "$sv" = "-" ] && api_ok "$api"; }; }; then
        ok "되돌림 완료 — 적용 전과 같은 build $cur 로 돌고 있습니다(API 가 답하는 build $sv)"
        [ -d "$root/app/failed_$NEW_BUILD" ] && printf '      실패한 판을 풀어 둔 것은 조사용으로 app/failed_%s 에 있습니다(지워도 됩니다)\n' "$NEW_BUILD"
      else bad "되돌린 뒤 상태를 확인하지 못했습니다(설치된 build $(build_of "$root"), API 가 답하는 build $sv) — cd $root && ./status.sh"; fi
      printf '      볼 것: %s · %s/logs/update_app_*.log\n' "$LOGF" "$root"
      return 1
    fi
    ok "패치 적용됨: build $cur → $NEW_BUILD (API 가 답하는 build $sv)"
  fi

  log "배포 후 확인 ./postcheck.sh --quick"
  in_root "$root" ./postcheck.sh --quick 2>&1 | grep -E '^(결과|실패|주의):' | sed 's/^/      /' || true
  if api_ok "$api"; then
    followup_stations "$root" "$api"
    followup_notes "$root" "$api" "$i"
  fi
  fix_owner "$root"
  cp "$LOGF" "$bk/watercast_patch.log" 2>/dev/null || true
  return 0
}

# ── 처음 설치(설치본이 없을 때) ────────────────────────────────────────────────
port_busy() { python3 - "$1" <<'PY'
import sys
port, hit = int(sys.argv[1]), False
for path in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        with open(path) as fh:
            next(fh)
            for ln in fh:
                f = ln.split()
                if len(f) > 3 and f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                    hit = True
    except (OSError, ValueError, StopIteration):
        pass
sys.exit(0 if hit else 1)
PY
  [ $? -eq 0 ] && return 0
  docker ps --format '{{.Ports}}' 2>/dev/null | grep -Eq "[:.]$1->"
}
known_pkg() { # known_pkg <파일 이름> — 이 패치 묶음이 아는 전체 패키지면 "sha256 바이트" 를 찍는다
  [ -f "$SELF/known_packages.txt" ] || return 1
  awk -v n="$1" '$3 == n { print $1, $2; f = 1; exit } END { exit f ? 0 : 1 }' "$SELF/known_packages.txt"
}
pkg_note() { # pkg_note <tar> — 크기와, 아는 판이면 끝까지 옮겨졌는지
  local size known ksize
  size=$(stat -c %s "$1" 2>/dev/null || echo 0)
  printf '%s' "$(du -h --apparent-size "$1" 2>/dev/null | cut -f1)"
  known=$(known_pkg "$(basename "$1")") || return 0
  ksize=${known##* }; [[ "$ksize" =~ ^[0-9]+$ ]] || return 0
  if [ "$size" = "$ksize" ]; then printf ' · 크기 맞음'; else printf ' · 끝까지 옮겨지지 않았습니다(%s / %s 바이트)' "$size" "$ksize"; fi
}
big_fs() { df -Pm -x tmpfs -x devtmpfs -x squashfs -x overlay 2>/dev/null | awk -v need="$1" 'NR > 1 && $4 >= need { printf "%s(%d GB 여유) ", $6, $4 / 1024 }'; }
who_has_port() { local w; w=$(docker ps --format '{{.Names}} {{.Ports}}' 2>/dev/null | grep -E "[:.]$1->" | awk '{print $1}' | paste -sd, -); if [ -n "$w" ]; then echo "컨테이너 $w"; else echo "docker 밖의 프로그램"; fi; }
I_SRC=""; I_TARGET=""; I_TODIR=""; I_WHY=""
plan_install() { # 쓸 전체 패키지(I_SRC)와 설치 폴더(I_TARGET)를 정한다 — 0 정함, 1 패키지 없음
  local src="" alt
  if [ -n "$PKG" ]; then [ -e "$PKG" ] || die 3 "전체 패키지가 없습니다: $PKG"; src="$(cd "$(dirname "$PKG")" && pwd)/$(basename "$PKG")"
  else
    src=$( { printf '%s\n' ${UNPACKED[@]+"${UNPACKED[@]}"}; printf '%s\n' ${TARS[@]+"${TARS[@]}"}; } | grep -v '^$' | sed 's/\.tar\.gz$/\t&/' | awk -F'\t' '{n=$1; sub(/.*\//,"",n); print n "\t" (NF>1 ? 0 : 1) "\t" $1 $2}' | sort -t$'\t' -k1,1V -k2,2n | tail -1 | cut -f3- )
    [ -n "$src" ] || return 1
  fi
  # 지난 실행이 풀다가 멈춘 폴더면 그 폴더가 아니라 원래 파일로 다시 푼다
  if [ -d "$src" ] && [ -f "$(dirname "$src")/.$(basename "$src").extracting" ]; then
    alt=$(printf '%s\n' ${TARS[@]+"${TARS[@]}"} | grep -F "/$(basename "$src").tar.gz" | head -1)
    [ -n "$alt" ] || die 2 "풀다가 멈춘 패키지 폴더만 있습니다: $src — 전체 패키지 파일을 알려 주세요: $CMD --package <watercast-…tar.gz>"
    TO="${TO:-$(dirname "$src")}"; src="$alt"
  fi
  I_SRC="$src"; I_WHY=""
  if [ -d "$src" ]; then I_TARGET="$src"; I_TODIR="$(dirname "$src")"; return 0; fi
  I_TODIR="${TO:-$(dirname "$src")}"
  if [ -z "$TO" ]; then
    local c need free first="$I_TODIR" name; name=$(basename "$src" .tar.gz)
    need=$(( $(stat -c %s "$src" 2>/dev/null || echo 0) / 1048576 * 135 / 100 + 500 ))
    for c in "$first" "${WATERCAST_PATCH_HOME:-}" "${HOME:-}"; do
      [ -n "$c" ] && [ -d "$c" ] || continue
      if [ -f "$c/.$name.extracting" ] || [ -f "$c/$name/.env" ]; then I_TODIR="$c"; break; fi   # 지난 실행이 쓰던 곳을 이어서 쓴다
      free=$(df -Pm "$c" 2>/dev/null | awk 'NR==2{print $4}')
      if [ -w "$c" ] && [ ! -e "$c/$name" ] && [ "${free:-0}" -ge "$need" ]; then I_TODIR="$c"; break; fi
    done
    if [ "$I_TODIR" != "$first" ]; then
      if [ -w "$first" ]; then I_WHY="전체 패키지가 있는 폴더($first)는 자리가 모자라 $I_TODIR 에 풉니다"
      else I_WHY="전체 패키지가 있는 폴더($first)에는 이 계정으로 쓸 수 없어 $I_TODIR 에 풉니다"; fi
    fi
  fi
  I_TARGET="$I_TODIR/$(basename "$src" .tar.gz)"
  return 0
}
check_slots() { # 새 설치본의 이름·포트가 비어 있는지 — 0 비어 있음, 1 겹침(비어 있는 값으로 다시 실행할 한 줄을 찍는다)
  local nm="${I_NAME:-watercast}" clash=0 n=2 spec label cur used=" " ports=()
  if docker inspect "$nm" >/dev/null 2>&1 || docker inspect "$nm-pipeline" >/dev/null 2>&1; then
    clash=1; bad "이름이 $nm 인 컨테이너가 이미 있습니다(패키지 설치본은 아님): $(docker ps -a --filter "name=^/${nm}\$" --format '이미지 {{.Image}} · {{.Status}}' 2>/dev/null | head -1)"
    while docker inspect "watercast$n" >/dev/null 2>&1 || docker inspect "watercast$n-pipeline" >/dev/null 2>&1; do n=$((n+1)); done
    nm="watercast$n"
  fi
  local want=" ${I_API:-18000} ${I_UI:-8501} ${I_PIPE:-8502} "
  for spec in "API:${I_API:-18000}" "화면:${I_UI:-8501}" "시연 화면:${I_PIPE:-8502}"; do
    label="${spec%%:*}"; cur="${spec##*:}"
    if port_busy "$cur"; then clash=1; bad "포트 $cur($label)을 이미 쓰고 있습니다: $(who_has_port "$cur")"
    elif [[ "$used" == *" $cur "* ]]; then clash=1; bad "포트 $cur($label)을 두 군데에 적었습니다 — 셋은 서로 달라야 합니다"
    else used="$used$cur "; ports+=("$cur"); continue; fi
    # 비어 있고, 이미 고른 것도 아니고, 나머지 둘이 쓰려는 번호도 아닌 것(셋이 서로 겹치면 기동이 실패한다)
    while port_busy "$cur" || [[ "$used" == *" $cur "* ]] || [[ "$want" == *" $cur "* ]]; do cur=$((cur+1)); done
    used="$used$cur "; ports+=("$cur")
  done
  [ "$clash" = "0" ] && return 0
  echo "      기존 것은 그대로 두고 비어 있는 이름·포트로 설치하려면 아래 한 줄을 그대로 실행하세요:"
  echo "        $CMD ${KEEP_TXT}--name $nm --api-port ${ports[0]} --ui-port ${ports[1]} --pipe-port ${ports[2]}"
  echo "      (기존 것을 내리고 기본 이름·포트로 설치하려면, 그것을 내린 뒤 같은 명령을 다시 실행)"
  return 1
}
do_install() {
  local src target to mark size_mb need_t need_d=0 free_t free_d droot fs_t fs_d known ksum ksize got rc newest_in
  plan_install || die 2 "전체 패키지를 찾지 못했습니다 — 전체 패키지(watercast-0.2.0-YYYYMMDD.tar.gz)를 이 서버에 올린 뒤 같은 명령을 다시 실행하세요. 이미 있는데 못 찾았으면: $CMD --package <그 파일>"
  src="$I_SRC"; target="$I_TARGET"; to="$I_TODIR"; DIAG_ROOTS+=("$target")
  mark="$to/.$(basename "$target").extracting"
  if [ -d "$src" ]; then log "풀어 둔 패키지를 씁니다: $target"; else log "전체 패키지 $src ($(pkg_note "$src")) → 풀 곳 $target"; fi
  [ -z "$I_WHY" ] || warn "$I_WHY (다른 곳에 풀려면 --to <폴더>)"
  if [ ! -d "$src" ] && [ -d "$target" ] && [ -f "$mark" ]; then
    warn "지난 실행이 풀다가 멈춘 폴더를 지우고 다시 풉니다: $target"
    case "$(basename "$target")" in watercast-[0-9]*) rm -rf "$target" ;; esac
  fi
  if [ ! -f "$target/.env" ]; then   # 새로 만들 .env 의 이름·포트가 비어 있는지 먼저 본다(이미 .env 가 있으면 그 설정을 따른다)
    check_slots || die 2 "이름·포트가 이미 쓰이고 있어 멈췄습니다(바꾼 것 없음) — 위에 찍힌 한 줄로 다시 실행하세요"
  fi
  if [ ! -d "$target" ]; then
    mkdir -p "$to" 2>/dev/null && [ -w "$to" ] || die 3 "이 계정($(id -un))으로는 풀 곳에 쓸 수 없습니다: $to — --to <쓸 수 있는 폴더> 를 붙이거나 sudo 로 다시 실행하세요"
    # 자리: 풀면 파일 크기의 1.3배쯤. 탐지 엔진이 든 판은 이미지가 아직 없으면 docker 저장 위치에도 자리가 든다
    size_mb=$(( $(stat -c %s "$src") / 1048576 )); need_t=$(( size_mb * 135 / 100 + 500 ))
    free_t=$(df -Pm "$to" | awk 'NR==2{print $4}'); fs_t=$(df -P "$to" | awk 'NR==2{print $1}')
    if [ "$size_mb" -ge 5000 ]; then
      docker image inspect "${NEW_IMAGE:-watercast-runtime:0.2.0}" >/dev/null 2>&1 || need_d=$((need_d + 3000))
      [ -n "$(docker images -q wbms 2>/dev/null | head -1)" ] || need_d=$((need_d + 17000))
    fi
    droot=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)
    free_d=""; [ "$need_d" -gt 0 ] && [ -n "$droot" ] && free_d=$(df -Pm "$droot" 2>/dev/null | awk 'NR==2{print $4}')
    if [ -n "$free_d" ]; then
      fs_d=$(df -P "$droot" 2>/dev/null | awk 'NR==2{print $1}')
      if [ "$fs_d" = "$fs_t" ]; then need_t=$((need_t + need_d))
      elif [ "$free_d" -lt "$need_d" ]; then die 3 "docker 저장 위치($droot)의 디스크 여유가 부족합니다 — 이미지 적재에 약 $((need_d / 1000)) GB 가 필요한데 $((free_d / 1024)) GB 남았습니다"; fi
    fi
    [ "$free_t" -ge "$need_t" ] || die 3 "풀 곳($to)의 디스크 여유가 부족합니다 — 약 $((need_t / 1000 + 1)) GB 가 필요한데 $((free_t / 1024)) GB 남았습니다. 여유 있는 곳: $(big_fs "$need_t")— --to <그 안의 폴더> 를 붙여 다시 실행하세요"
    # 온전한지: 옆에 .sha256 이 있으면 그것으로, 없으면 이 패치 묶음이 아는 크기·체크섬으로(tar.gz 만 옮겨 둔 경우)
    if [ -f "$src.sha256" ]; then
      log "전체 패키지 체크섬 확인(1~2분)"
      hb_start 30 "확인 중"
      ( cd "$(dirname "$src")" && LC_ALL=C sha256sum -c "$(basename "$src").sha256" >/dev/null 2>&1 ); rc=$?; hb_stop
      [ "$rc" = "0" ] || die 3 "전체 패키지 체크섬이 맞지 않습니다 — 옮기는 중에 깨졌거나 끝까지 옮겨지지 않았습니다. 다시 옮겨 주세요: $src"
      ok "전체 패키지 체크섬 일치"
    elif known=$(known_pkg "$(basename "$src")"); then
      ksum=${known%% *}; ksize=${known##* }
      if [[ "$ksize" =~ ^[0-9]+$ ]] && [ "$(stat -c %s "$src")" != "$ksize" ]; then
        die 3 "전체 패키지가 끝까지 옮겨지지 않았습니다 — 지금 $(stat -c %s "$src") 바이트, 원래 $ksize 바이트. 옮기는 중이면 끝난 뒤에, 아니면 다시 옮긴 뒤에 같은 명령을 실행하세요: $src"
      fi
      log "전체 패키지 체크섬 확인(1~2분)"
      hb_start 30 "확인 중"; got=$(sha256sum "$src" | cut -d' ' -f1); hb_stop
      [ "$got" = "$ksum" ] || die 3 "전체 패키지가 깨졌습니다(체크섬 불일치) — 다시 옮겨 주세요: $src"
      ok "전체 패키지 체크섬 일치"
    else warn "$(basename "$src").sha256 이 옆에 없고 이 패치 묶음이 모르는 판이라 체크섬을 확인하지 못했습니다(깨져 있으면 푸는 중에 멈춥니다)"; fi
    : > "$mark" 2>/dev/null || true   # 풀다가 끊기면 다음 실행이 이 표시를 보고 지우고 다시 푼다
    log "푸는 중(약 $(( (size_mb * 128 / 100 + 1023) / 1024 )) GB, 3~5분)"
    hb_start 30 "푸는 중" "$target"
    tar --no-same-owner -xzf "$src" -C "$to"; rc=$?; hb_stop
    [ "$rc" = "0" ] || die 1 "전체 패키지를 풀지 못했습니다(위 tar 오류) — 파일이 깨졌거나 디스크가 찼습니다: $src"
    rm -f "$mark"
    # sudo 로 실행했으면 설치 폴더를 sudo 를 부른 계정 것으로 둔다(나중에 그 계정으로 update_app.sh·자료 갱신을 돌린다)
    [ "$(id -u)" = "0" ] && [ -n "${SUDO_UID:-}" ] && chown -R "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$target"
  fi
  is_pkg_root "$target" || die 1 "푼 폴더가 패키지 모양이 아닙니다: $target"
  mkdir -p "$target/logs/patch_$TS" && refresh_pkg_files "$target" "$target/logs/patch_$TS"   # 옛 패키지면 설치 스크립트부터 새 판으로
  [ ${#REPLACED[@]} -gt 0 ] && ok "패키지의 스크립트·문서 ${#REPLACED[@]}개를 새 판으로 맞춤: ${REPLACED[*]}"
  newest_in=$(ls "$target"/app/watercast-app-*.tar.gz 2>/dev/null | sed -n 's/.*-\([0-9]\{14\}\)\.tar\.gz$/\1/p' | sort | tail -1)
  if [ -z "$newest_in" ] || [ "$newest_in" -lt "$NEW_BUILD" ]; then
    cp "$BUNDLE" "$target/app/" && { [ ! -f "$BUNDLE.sha256" ] || cp "$BUNDLE.sha256" "$target/app/"; } || die 1 "앱 묶음을 app/ 에 넣지 못했습니다"
    ok "패치 묶음을 app/ 에 넣음 — install.sh 가 번호가 가장 높은 묶음(build $NEW_BUILD)을 올립니다"
  fi
  if [ ! -f "$target/.env" ]; then
    cp "$target/.env.example" "$target/.env"
    sed -i "s/^RUN_AS=.*/RUN_AS=$(stat -c '%u:%g' "$target")/" "$target/.env"      # 탐지 산출물을 쓸 계정 = 설치 폴더 소유자
    [ -n "$I_NAME" ] && sed -i "s/^WATERCAST_NAME=.*/WATERCAST_NAME=$I_NAME/" "$target/.env"
    [ -n "$I_API" ]  && sed -i "s/^WATERCAST_API_PORT=.*/WATERCAST_API_PORT=$I_API/" "$target/.env"
    [ -n "$I_UI" ]   && sed -i "s/^WATERCAST_UI_PORT=.*/WATERCAST_UI_PORT=$I_UI/" "$target/.env"
    [ -n "$I_PIPE" ] && sed -i "s/^WATERCAST_PIPE_PORT=.*/WATERCAST_PIPE_PORT=$I_PIPE/" "$target/.env"
    ok ".env 를 만들었습니다(RUN_AS $(envval "$target" RUN_AS)) — 기상청 키·연계 값은 나중에 .env 에 적고 ./start.sh"
  else ok "이미 있는 .env 를 그대로 씁니다"; fi
  log "설치 ./install.sh (이미지 두 개 적재 포함 15~30분 — 이미지가 이미 있으면 3분쯤)"
  hb_start 120 "설치 중"
  ( cd "$target" && ./install.sh ) 3>&- 4>&-; rc=$?; hb_stop
  [ "$rc" = "0" ] || die 1 "설치 실패(install.sh 종료 코드 $rc) — 위에 찍힌 단계에서 멈췄습니다. 원인을 고친 뒤 같은 명령을 다시 실행하세요(이어서 할 일을 도구가 정합니다)"
  log "배포 후 확인 ./postcheck.sh"
  ( cd "$target" && ./postcheck.sh 2>&1 | grep -E '^(결과|실패|주의):' | sed 's/^/      /' ) 3>&- 4>&- || true
  local api="http://127.0.0.1:$(envval "$target" WATERCAST_API_PORT)"; [ "$api" = "http://127.0.0.1:" ] && api="http://127.0.0.1:18000"
  local sv; sv=$(served_build "$api")
  [ "$sv" = "$NEW_BUILD" ] && ok "처음 설치 완료: $target · API $api · build $sv" || warn "설치는 끝났지만 API 가 build $sv 로 답합니다(기대 $NEW_BUILD) — cd $target && ./status.sh"
  cat <<TXT
      남은 순서(처음_설치_순서.md 5~8절, 바깥 연결이 필요한 것):
        cd $target
        python3 app/current/scripts/refresh_feeds.py                      # 수위·기상을 어제까지
        python3 app/current/scripts/refresh_feeds.py --print-cron         # 찍힌 두 줄을 crontab -e 에
        ./gpu_check.sh                                                    # GPU 판정(아니어도 탐지는 CPU 로 된다)
TXT
  [ "$sv" = "$NEW_BUILD" ]
}

# ── 실행 ───────────────────────────────────────────────────────────────────────
log "1) 이 서버에서 설치본 찾기"
for d in ${DIRS[@]+"${DIRS[@]}"}; do
  [ -d "$d" ] || die 3 "--dir 폴더가 없습니다: $d"
  is_pkg_root "$d" || die 3 "--dir 폴더가 WATERCAST 설치 폴더가 아닙니다(update_app.sh·common.sh·docker-compose.yml·app/ 필요): $d"
  has_app "$d" || die 2 "--dir 폴더는 풀어만 두고 설치하지 않은 패키지입니다(app/current 없음): $d — 처음 설치는 --install"
done
scan_containers
RUNNING=(); for ((i = 0; i < N; i++)); do [ "${CSTATE[i]}" = "running" ] && RUNNING+=("$i"); done
if [ ${#RUNNING[@]} -eq 0 ] || [ "$MODE" != "apply" ] || [ ${#SEARCH_ROOTS[@]} -gt 0 ]; then
  [ ${#DIRS[@]} -gt 0 ] && [ "$MODE" = "apply" ] || { log "   폴더도 찾아봅니다(최대 150초)"; search_fs; }
fi
for d in ${DIRS[@]+"${DIRS[@]}"}; do add_root "$d"; done
RUNNING=(); STOPPED=(); for ((i = 0; i < N; i++)); do if [ "${CSTATE[i]}" = "running" ]; then RUNNING+=("$i"); else STOPPED+=("$i"); fi; done
[ -n "$SEARCH_NOTE" ] && warn "$SEARCH_NOTE"
if [ "$N" -eq 0 ]; then warn "설치본을 찾지 못했습니다(패키지 설치본으로 돌고 있는 컨테이너도, update_app.sh 가 있는 설치 폴더도 없음)"
else ok "설치본 ${N}개 (돌고 있음 ${#RUNNING[@]} · 멈춰 있음 ${#STOPPED[@]})"; for ((i = 0; i < N; i++)); do describe "$i"; done; fi
if [ "$N" -eq 0 ] || [ "$MODE" = "install" ]; then
  for d in ${UNPACKED[@]+"${UNPACKED[@]}"}; do printf '  풀어만 둔 패키지(설치 전): %s\n' "$d"; done
  for d in ${TARS[@]+"${TARS[@]}"}; do printf '  전체 패키지 파일: %s (%s)\n' "$d" "$(pkg_note "$d")"; done
fi

if [ "$MODE" = "check" ]; then
  log "2) 여기까지만 봅니다(--check, 바꾼 것 없음)"
  if [ ${#RUNNING[@]} -eq 1 ]; then echo "      적용: $CMD"
  elif [ ${#RUNNING[@]} -gt 1 ]; then echo "      적용: $CMD --all   또는   $CMD --dir <위 폴더 가운데 하나>"
  elif [ ${#STOPPED[@]} -gt 0 ]; then echo "      돌고 있는 설치본이 없습니다. 멈춰 있는 설치본에 적용하고 기동: $CMD --dir <위 폴더>"
  elif [ ${#UNPACKED[@]} -gt 0 ] || [ ${#TARS[@]} -gt 0 ] || [ -n "$PKG" ]; then
    if plan_install; then
      echo "      설치본이 없어, 실행하면 전체 패키지로 처음 설치합니다(이 패치를 넣은 채): $CMD"
      if [ -d "$I_SRC" ]; then echo "        쓸 전체 패키지(풀어 둔 폴더): $I_SRC"; else echo "        쓸 전체 패키지: $I_SRC ($(pkg_note "$I_SRC")) → 풀 곳 $I_TARGET"; fi
      if [ -f "$I_TARGET/.env" ]; then echo "        이름·포트: 그 폴더의 .env 를 따릅니다"
      elif check_slots; then echo "        이름·포트: ${I_NAME:-watercast} · API ${I_API:-18000} · 화면 ${I_UI:-8501} · 시연 화면 ${I_PIPE:-8502} (모두 비어 있음)"; fi
    fi
  else echo "      전체 패키지(watercast-0.2.0-YYYYMMDD.tar.gz)를 이 서버에 올린 뒤 같은 명령을 실행하세요: $CMD   (못 찾으면 --package <그 파일>)"; fi
  exit 0
fi

if [ "$MODE" = "install" ]; then
  [ ${#RUNNING[@]} -eq 0 ] || die 2 "이미 돌고 있는 설치본이 있습니다 — --install 없이 실행하면 그 설치본에 패치만 올립니다"
  [ ${#STOPPED[@]} -eq 0 ] || warn "멈춰 있는 설치본은 그대로 두고 새로 설치합니다"
  log "2) 처음 설치"
  do_install; exit $?
fi

TARGETS=()
if [ ${#DIRS[@]} -gt 0 ]; then for d in "${DIRS[@]}"; do TARGETS+=("${IDX[$(realdir "$d")]}"); done
elif [ ${#RUNNING[@]} -eq 1 ]; then TARGETS=("${RUNNING[0]}")
elif [ ${#RUNNING[@]} -gt 1 ]; then
  [ "$ALL" = "1" ] || die 2 "돌고 있는 설치본이 여러 개입니다 — 전부면 --all, 하나면 --dir <폴더> 를 붙여 다시 실행하세요"
  TARGETS=("${RUNNING[@]}")
elif [ ${#STOPPED[@]} -gt 0 ]; then
  die 2 "돌고 있는 설치본이 없습니다. 멈춰 있는 설치본에 적용하고 기동하려면: $CMD --dir <위 폴더>   (그것은 두고 전체 패키지로 새로 설치하려면: $CMD --install)"
else
  if [ ${#UNPACKED[@]} -gt 0 ] || [ ${#TARS[@]} -gt 0 ] || [ -n "$PKG" ]; then
    log "2) 설치본이 없습니다 — 전체 패키지로 처음 설치합니다(이 패치를 넣은 채)"
    do_install; exit $?
  fi
  die 2 "설치본도 전체 패키지도 찾지 못했습니다 — 전체 패키지(watercast-0.2.0-YYYYMMDD.tar.gz)를 이 서버에 올린 뒤 같은 명령을 다시 실행하세요. 이미 있는데 못 찾았으면: $CMD --package <그 파일>   (설치 폴더를 알면: $CMD --dir <폴더>)"
fi

log "2) 패치 적용"
FAILED=0; DONE=0
for i in "${TARGETS[@]}"; do
  patch_one "$i"; rc=$?
  if [ "$rc" = "0" ]; then DONE=$((DONE+1)); else FAILED=$((FAILED+1)); LAST_RC=$rc; fi
done
log "3) 결과"
if [ "$FAILED" -eq 0 ]; then ok "설치본 ${DONE}개 모두 build $NEW_BUILD 입니다"
else bad "실패 ${FAILED}개 · 성공 ${DONE}개 — 실패한 설치본은 적용 전 상태로 되돌렸습니다(위 기록)"; fi
if [ ${#LEFT[@]} -gt 0 ]; then
  warn "남은 일 ${#LEFT[@]}건(패치와 별개, 사람이 할 것)"
  for l in "${LEFT[@]}"; do printf '      - %s\n' "$l"; done
fi
[ "$FAILED" -eq 0 ] || exit "${LAST_RC:-1}"
