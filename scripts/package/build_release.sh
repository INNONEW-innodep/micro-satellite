#!/usr/bin/env bash
# WATERCAST 설치 패키지 빌드 — 2세부(이노뎁) 수체 탐지 + 수위·시계열 예측 서비스를 다른 기관(1세부·3세부·현장)이 받아서 docker 로 올리는 묶음.
#
# 구성(2026-10-26): 패키지 하나에 **탐지 엔진까지 전부** 들어간다 — "런타임 컨테이너 + 앱 바이너리 + 탐지 엔진 + 데이터"
#   images/watercast-runtime-<ver>.tar.gz      플랫폼 런타임 이미지(python 3.11 + 의존성 + docker CLI, 앱 코드 없음) — 의존성이 바뀔 때만 교체
#   images/wbms-0.13.tar.gz                    수체 탐지 엔진 이미지(시립대 인수, TF 2.14·CUDA 11.8, 11 GB) — 재빌드본을 받으면 교체
#   app/watercast-app-<ver>-<stamp>.tar.gz     앱 바이너리(backend·화면·지역 자료·스크립트 + VERSION.json) — 코드가 바뀌면 이것만 ./update_app.sh
#   data/incoming/handover/03_model|05_l1_pre|06_aux   탐지 모델 가중치 · 전처리 입력 영상 · 보조자료(DEM 등, 정답 라벨 제외)
#   data/wbms_runs/                            이미 탐지한 장면의 마스크 캐시
#
#   scripts/package/build_release.sh                 전체 패키지 (약 40 GB, 수십 분)  → dist/watercast-<ver>-<yyyymmdd>.tar.gz
#   scripts/package/build_release.sh --app-only      앱 묶음만 dist/ 에 (코드 교체 배포용, 수 초)
#   scripts/package/build_release.sh --patch-kit     패치 묶음(dist/ 의 가장 새 앱 묶음 + 자동 적용 도구 watercast_patch.sh + 스크립트·문서 새 판, 약 86 MB)
#                                                    → dist/watercast-patch-<버전>-<빌드>.run (파일 하나, `bash <파일>.run` 한 줄로 적용) 과 같은 내용의 .tar.gz
#   scripts/package/build_release.sh --lite          탐지 엔진·입력 영상을 뺀 작은 묶음(0.5 GB) — 화면·예측 시연 전용, 새 영상 탐지는 안 됨
#   scripts/package/build_release.sh --no-build      런타임 이미지를 다시 빌드하지 않고 기존 태그 사용
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
VER=$(python3 -c "import re;print(re.search(r'version: str = \"([^\"]+)\"', open('backend/app/config.py').read()).group(1))")
STAMP=$(date +%Y%m%d)
BUILD_ID=$(date +%Y%m%d%H%M%S)
NAME="watercast-${VER}-${STAMP}"
OUT="dist/${NAME}"  # --lite 는 아래에서 이름을 바꾼다
IMAGE="watercast-runtime:${VER}"
GIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
WITH_WBMS=1; BUILD=1; APP_ONLY=0; PATCH_KIT=0
for arg in "$@"; do case "$arg" in --lite) WITH_WBMS=0;; --with-wbms) WITH_WBMS=1;; --no-build) BUILD=0;; --app-only) APP_ONLY=1;; --patch-kit) PATCH_KIT=1;; *) echo "알 수 없는 인자 $arg" >&2; exit 2;; esac; done
log() { printf '\033[1;34m[build]\033[0m %s\n' "$*"; }

# ── 앱 묶음 ────────────────────────────────────────────────────────────────
# .dockerignore 의 제외 규칙을 그대로 써서 예전 이미지에 들어가던 것과 같은 파일 집합을 담는다.
# 주의: 슬래시 없는 이름(예: .env, node_modules)은 여기서는 깊이에 상관없이 빠진다(이미지 빌드는 최상위만 뺀다).
#       최상위 것만 빼야 하면 .dockerignore 에 /docs 처럼 앞에 슬래시를 붙인다 — 안 붙이면 2_time_series_prediction/docs 같은 것도 같이 빠진다.
build_app_bundle() { # build_app_bundle <출력 디렉터리>
  local dest="$1" bundle="watercast-app-${VER}-${BUILD_ID}" stage
  stage=$(mktemp -d "${TMPDIR:-/tmp}/wc_app.XXXXXX")
  mkdir -p "$stage/$bundle"
  local excludes=()
  while IFS= read -r line; do
    line="${line%%#*}"; line="${line// /}"
    [ -z "$line" ] && continue
    case "$line" in
      '!'*) continue ;;
      '**/'*) excludes+=("--exclude=${line#**/}") ;;
      /*) excludes+=("--exclude=./${line#/}") ;;
      */*) excludes+=("--exclude=./$line") ;;
      *) excludes+=("--exclude=$line") ;;
    esac
  done < .dockerignore
  tar -c "${excludes[@]}" --exclude=./dist --exclude=./.git -f - . | tar -x -C "$stage/$bundle" -f -
  rm -rf "$stage/$bundle/backend/data" "$stage/$bundle/data"
  # 자료 갱신 안내는 앱 묶음에도 넣는다 — 앱만 교체한 설치본에서도 app/current/자료_갱신_안내.md 로 읽힌다
  cp packaging/자료_갱신_안내.md "$stage/$bundle/자료_갱신_안내.md"
  python3 - "$stage/$bundle/VERSION.json" "$VER" "$BUILD_ID" "$GIT" "$IMAGE" <<'PY'
import json, sys, datetime
path, ver, build, git, image = sys.argv[1:6]
json.dump({"version": ver, "build": build, "git": git, "runtime_image": image,
           "built_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
           "note_ko": "설치 패키지 앱 묶음. 런타임 이미지(runtime_image)는 그대로 두고 ./update_app.sh 로 이 묶음만 교체한다."},
          open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
PY
  [ -f "$stage/$bundle/docker/entrypoint.sh" ] && [ -d "$stage/$bundle/backend/app" ] && [ -d "$stage/$bundle/regions" ] \
    || { echo "앱 묶음 내용이 비정상입니다(docker/entrypoint.sh·backend/app·regions 필요)" >&2; exit 1; }
  # 업무 화면(ui_next)은 뜰 때 이 그림을 읽는다 — 없으면 화면 전체가 오류로 멈춘다
  [ -f "$stage/$bundle/2_time_series_prediction/docs/examples/02_converted_images.png" ] \
    || { echo "앱 묶음에 업무 화면이 읽는 그림(2_time_series_prediction/docs/examples)이 없습니다 — .dockerignore 의 제외 규칙을 확인하세요" >&2; exit 1; }
  mkdir -p "$dest"
  tar -C "$stage" -czf "$dest/$bundle.tar.gz" "$bundle"
  (cd "$dest" && sha256sum "$bundle.tar.gz" > "$bundle.tar.gz.sha256")
  rm -rf "$stage"
  log "    앱 묶음 → $dest/$bundle.tar.gz ($(du -h "$dest/$bundle.tar.gz" | cut -f1), build $BUILD_ID, git $GIT)"
}

# ── 패치 묶음 ──────────────────────────────────────────────────────────────
# 이미 설치된 서버용: 앱 묶음 + 자동 적용 도구 + 설치 폴더에 놓이는 스크립트·문서의 새 판. 설치 위치를 몰라도 도구가 찾아 올린다.
# 앱 묶음은 새로 만들지 않는다 — dist/ 에서 번호가 가장 높은 것을 그대로 넣는다(코드가 바뀌었으면 먼저 --app-only).
if [ "$PATCH_KIT" = "1" ]; then
  bundle=$(ls dist/watercast-app-"${VER}"-*.tar.gz 2>/dev/null | sort | tail -1)
  [ -n "$bundle" ] && [ -f "$bundle.sha256" ] || { echo "dist/ 에 앱 묶음(+.sha256)이 없습니다 — 먼저 --app-only" >&2; exit 1; }
  kit="watercast-patch-$(basename "$bundle" .tar.gz | sed 's/^watercast-app-//')"
  log "패치 묶음 $kit (앱 묶음 $(basename "$bundle"))"
  rm -rf "dist/$kit"; mkdir -p "dist/$kit/pkg"
  cp packaging/watercast_patch.sh "$bundle" "$bundle.sha256" "dist/$kit/"
  sed "s|watercast-patch-<버전>-<빌드>|$kit|g; s|watercast-app-<버전>-<빌드>|$(basename "$bundle" .tar.gz)|g; s|<빌드>|${kit##*-}|g" packaging/패치_적용_안내.md > "dist/$kit/패치_적용_안내.md"
  # 설치 폴더에 놓이는 것 가운데 설정이 아닌 것만 — .env·docker-compose.yml 은 설치본 것을 그대로 둔다
  cp packaging/*.sh "dist/$kit/pkg/"
  sed -i "s|watercast-runtime:0.2.0|$IMAGE|g" "dist/$kit/pkg/common.sh"
  cp packaging/README_설치.md packaging/배포_실행순서.md packaging/패키지_안내.md packaging/현장_배포_절차.md packaging/자료_갱신_안내.md packaging/패치_적용_안내.md "dist/$kit/pkg/"
  cp docs/liaison/연계정리_이노뎁_2세부_작성본.md "dist/$kit/pkg/연계정리_이노뎁_2세부.md"
  cp docs/liaison/3세부_연동_API_안내_2026-12-04.md "dist/$kit/pkg/연동_API_안내.md"
  # 전체 패키지의 체크섬·크기 — 받는 쪽에 tar.gz 만 옮겨져 있어도(.sha256 없이) 도구가 끝까지 옮겨졌는지·깨지지 않았는지 확인한다
  : > "dist/$kit/known_packages.txt"
  for s in dist/watercast-"${VER}"-[0-9]*.tar.gz.sha256; do
    [ -f "$s" ] || continue
    t="${s%.sha256}"; case "$t" in *-lite.tar.gz) continue ;; esac
    printf '%s  %s  %s\n' "$(cut -d' ' -f1 "$s")" "$( [ -f "$t" ] && stat -c %s "$t" || echo - )" "$(basename "$t")" >> "dist/$kit/known_packages.txt"
  done
  chmod +x "dist/$kit"/*.sh "dist/$kit/pkg"/*.sh
  tar -C dist -czf "dist/$kit.tar.gz" "$kit"
  (cd dist && sha256sum "$kit.tar.gz" > "$kit.tar.gz.sha256")
  # 파일 하나로 실행되는 판: 받는 쪽은 체크섬·풀기 없이 `bash <파일>.run` 한 줄(파일이 스스로 확인하고 푼다)
  scripts/package/make_patch_run.sh "dist/$kit.tar.gz" "dist/$kit.run"
  log "완료 → dist/$kit.run ($(du -h "dist/$kit.run" | cut -f1)) — 서버에서: bash $kit.run   (풀어서 쓰는 판은 dist/$kit.tar.gz)"
  exit 0
fi

if [ "$APP_ONLY" = "1" ]; then
  log "앱 묶음만 빌드 (코드 교체 배포용)"
  build_app_bundle dist
  log "완료 — 서버에서: ./update_app.sh app/$(ls -t dist/watercast-app-*.tar.gz | head -1 | xargs basename)"
  exit 0
fi

if [ "$WITH_WBMS" = "0" ]; then NAME="${NAME}-lite"; OUT="dist/${NAME}"; fi
log "패키지 $NAME → $OUT $( [ "$WITH_WBMS" = "1" ] && echo "(탐지 엔진 포함)" || echo "(lite — 탐지 엔진 제외)")"
rm -rf "$OUT"; mkdir -p "$OUT"/{images,app,data,backend/data,src,logs}

# ── 1. 런타임 이미지 ───────────────────────────────────────────────────────
if [ "$BUILD" = "1" ]; then
  log "1/7 런타임 이미지 빌드 $IMAGE (Dockerfile --target runtime)"
  docker build --target runtime -t "$IMAGE" . >/dev/null
fi
docker image inspect "$IMAGE" >/dev/null
log "    docker save → images/watercast-runtime-${VER}.tar.gz"
docker save "$IMAGE" | gzip -1 > "$OUT/images/watercast-runtime-${VER}.tar.gz"

# ── 2. 앱 묶음 ─────────────────────────────────────────────────────────────
log "2/7 앱 묶음"
build_app_bundle "$OUT/app"

# ── 3. 런타임 데이터 (작음) — 탐지 캐시, 전처리 사이드카, 융합 번들, 기상 CSV ──
log "3/7 런타임 데이터"
H=data/incoming/handover
mkdir -p "$OUT/data/wbms_runs" "$OUT/data/incoming/handover"
rsync -a --include='*/' --include='WB_*' --exclude='*' data/wbms_runs/wb/ "$OUT/data/wbms_runs/wb/"
[ -d data/wbms_runs/wb_planet ] && rsync -a --include='*/' --include='WB_*' --exclude='*' data/wbms_runs/wb_planet/ "$OUT/data/wbms_runs/wb_planet/" || true
mkdir -p "$OUT/$H/05_l1_pre"
rsync -a --include='*/' --include='*_meta.json' --exclude='*' "$H/05_l1_pre/" "$OUT/$H/05_l1_pre/"
mkdir -p "$OUT/$H/02_package/deploy_package/config"
rsync -a "$H/02_package/deploy_package/config/" "$OUT/$H/02_package/deploy_package/config/"
mkdir -p "$OUT/$H/06_aux"
[ -f "$H/06_aux/busan_aws_2019_202004.csv" ] || { echo "융합 보정용 기상 CSV 가 없습니다: $H/06_aux/busan_aws_2019_202004.csv" >&2; exit 1; }
cp "$H/06_aux/busan_aws_2019_202004.csv" "$OUT/$H/06_aux/"
mkdir -p "$OUT"/backend/data/{regions,wbms_jobs,wbms_products,wbms_fusion,results}
touch "$OUT"/backend/data/.keep "$OUT"/logs/.keep

# ── 4. 소스 (호스트 러너용 — 표준 라이브러리만 쓴다) ────────────────────────
log "4/7 소스 (실탐지 러너·연계 모듈)"
mkdir -p "$OUT/src/scripts" "$OUT/src/backend/app/wbms"
cp scripts/wbms_chain_runner.py "$OUT/src/scripts/"
cp scripts/eval_iitp_indicator.py "$OUT/src/scripts/"   # TTA TC2 시험용 — 표준 라이브러리만, 설치본 API(localhost:18000)로 실행
cp backend/app/wbms/liaison.py backend/app/wbms/liaison_log.py "$OUT/src/backend/app/wbms/"
touch "$OUT/src/backend/__init__.py" "$OUT/src/backend/app/__init__.py" "$OUT/src/backend/app/wbms/__init__.py"

# ── 5. 스크립트·설정·문서 ───────────────────────────────────────────
log "5/7 스크립트·설정·문서"
cp packaging/*.sh packaging/docker-compose.yml packaging/docker-compose.smss-net.yml packaging/.env.example "$OUT/"
sed -i "s|watercast-runtime:0.2.0|$IMAGE|g" "$OUT/docker-compose.yml" "$OUT/.env.example" "$OUT/common.sh"
cp packaging/README_설치.md "$OUT/README_설치.md"
# 처음 설치 한 장 — 명령을 그대로 붙여 넣을 수 있게 파일 이름 자리표시를 이 패키지 이름으로 바꿔 넣는다
sed "s|watercast-<버전>-<날짜>|$NAME|g" packaging/처음_설치_순서.md > "$OUT/처음_설치_순서.md"
cp packaging/배포_실행순서.md "$OUT/배포_실행순서.md"
cp packaging/패키지_안내.md "$OUT/패키지_안내.md"
cp packaging/현장_배포_절차.md "$OUT/현장_배포_절차.md"
cp packaging/자료_갱신_안내.md "$OUT/자료_갱신_안내.md"
cp packaging/패치_적용_안내.md "$OUT/패치_적용_안내.md"
cp docs/liaison/연계정리_이노뎁_2세부_작성본.md "$OUT/연계정리_이노뎁_2세부.md"
cp docs/liaison/3세부_연동_API_안내_2026-12-04.md "$OUT/연동_API_안내.md"   # 다른 모듈이 수위·수체 예측을 가져갈 때 쓰는 API 명세
chmod +x "$OUT"/*.sh

# ── 6. 탐지 엔진 (기본 포함 — 패키지 하나로 1세부 연동) ─────────────────────────
if [ "$WITH_WBMS" = "1" ]; then
  log "6/7 탐지 엔진: wbms:0.13 이미지(11 GB) + 모델 가중치 + 전처리 입력 영상 + 보조자료 — 수십 분"
  docker image inspect wbms:0.13 >/dev/null || { echo "wbms:0.13 이미지가 로컬에 없습니다 (docker load 뒤 다시)" >&2; exit 1; }
  docker save wbms:0.13 | gzip -1 > "$OUT/images/wbms-0.13.tar.gz"
  mkdir -p "$OUT/$H/03_model" "$OUT/$H/05_l1_pre" "$OUT/$H/06_aux"
  rsync -a "$H/03_model/" "$OUT/$H/03_model/"
  rsync -a "$H/05_l1_pre/" "$OUT/$H/05_l1_pre/"
  # 정답 라벨(학습·검증용 2.2 GB)은 탐지에 쓰지 않으므로 뺀다
  rsync -a --exclude='Labels_GT*' "$H/06_aux/" "$OUT/$H/06_aux/"
  log "    탐지 엔진 포함: $(du -sh "$OUT/images/wbms-0.13.tar.gz" | cut -f1) 이미지 · $(find "$OUT/$H/05_l1_pre" -name 'Pre_*.tif' | wc -l) 입력 장면"
else
  log "6/7 탐지 엔진 제외 (--lite) — 새 영상 탐지 불가, 캐시된 장면만"
fi

# ── 7. 매니페스트·체크섬·tar ──────────────────────────────────────────
log "7/7 매니페스트·체크섬"
python3 - "$OUT" "$VER" "$IMAGE" "$STAMP" "$BUILD_ID" "$GIT" <<'PY'
import json, os, subprocess, sys
out, ver, image, stamp, build_id, git = sys.argv[1:7]
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
files = []
for root, _, names in os.walk(out):
    for n in names:
        p = os.path.join(root, n); files.append((os.path.relpath(p, out), os.path.getsize(p)))
app = [f for f, _ in files if f.startswith("app/") and f.endswith(".tar.gz")]
manifest = {
    "name": os.path.basename(out), "version": ver, "built": stamp, "git": git,
    "runtime_image": image, "runtime_image_id": sh(f"docker image inspect -f '{{{{.Id}}}}' {image}"),
    "runtime_image_size_bytes": int(sh(f"docker image inspect -f '{{{{.Size}}}}' {image}") or 0),
    "app_bundle": app[0] if app else None, "app_build": build_id,
    "detection_engine_included": os.path.exists(os.path.join(out, "images", "wbms-0.13.tar.gz")),
    "layout_ko": "런타임 컨테이너(images/watercast-runtime) + 앱 바이너리(app/) + 탐지 엔진(images/wbms-0.13 + data/incoming/handover) — 코드만 바뀌면 app 묶음을 ./update_app.sh 로 교체, 의존성이 바뀌면 런타임 이미지 교체, 탐지 재빌드본을 받으면 wbms 이미지 교체",
    "contents": {
        "images/": "런타임 이미지 watercast-runtime (python 3.11 + 의존성 + docker CLI, 앱 코드 없음) · 탐지 엔진 이미지 wbms-0.13 (lite 묶음에는 없음)",
        "app/": "앱 묶음 watercast-app-<ver>-<build>.tar.gz (+ .sha256). install.sh 가 app/current 로 푼다",
        "data/wbms_runs/": "탐지 캐시 마스크 GeoTIFF + meta/qc (부산 ICEYE 4 · PlanetScope 4 · 대청 PlanetScope 10)",
        "data/incoming/handover/": "탐지 모델 가중치(03_model) · 전처리 입력 영상(05_l1_pre) · 보조자료 DEM 등(06_aux) · 융합 LSTM 번들 · 기상 CSV (lite 묶음은 사이드카 JSON·번들·CSV 만)",
        "backend/data/": "쓰기 디렉터리 (잡 상태·규약 산출물·사용자 지역·예측 결과)",
        "src/": "호스트 실탐지 러너와 연계 모듈 (python3 표준 라이브러리만)",
        "logs/": "설치·교체·확인 스크립트 로그와 보고서",
    },
    "n_files": len(files), "total_bytes": sum(s for _, s in files),
    "requires": {"docker": ">=24", "docker compose": "v2", "python3": ">=3.9 (스모크·러너)", "ports": ["18000", "8501", "8502"]},
}
json.dump(manifest, open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
PY
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C dist -czf "dist/${NAME}.tar.gz" "$NAME"
log "완료: dist/${NAME}.tar.gz ($(du -h "dist/${NAME}.tar.gz" | cut -f1))  디렉터리 $(du -sh "$OUT" | cut -f1)"
