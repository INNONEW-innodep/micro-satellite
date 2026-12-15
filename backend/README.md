# 수체 시계열 예측 백엔드

앞단 수체 탐지 결과를 입력받아 **모델과 무관한 동일 API**로 미래 수체 마스크, 면적,
선택적 수위, 위험 규칙 결과를 내보내는 FastAPI 서비스입니다. 학습 모델이 준비되기 전에는
`persistence`, `irregular-area-trend`, `weather-morphology` 기준 모델로 전체 연동을 검증할 수 있고, 이후 어댑터만
추가하면 UI와 API 계약은 그대로 유지됩니다.

```mermaid
flowchart LR
    A[NPY / PNG / TIFF 시퀀스] --> B[입력 정규화]
    W[KMA ASOS 또는 전달된 기상 행] --> C[모델 어댑터 Registry]
    B --> C
    C --> D[공통 후처리]
    D --> E[면적 · 선택적 수위 · 위험 규칙]
    E --> F[JSON / CSV / NPY / PNG / TIFF / ZIP]
```

## 실행

저장소 루트에서 다음을 실행합니다.

```bash
python3 -m venv .venv-backend
.venv-backend/bin/pip install -r backend/requirements.txt
.venv-backend/bin/uvicorn backend.app.main:app --reload --port 8000
```

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI JSON: `http://localhost:8000/openapi.json`
- 결과 저장 위치: 기본 `backend/data/results`, 변경 시 `BACKEND_RESULT_DIR`

## API

| Method | Path | 용도 |
|---|---|---|
| GET | `/api/v1/health` | 서비스·모델·저장소 상태 |
| GET | `/api/v1/models` | 교체 가능한 모델 목록과 옵션 |
| GET | `/api/v1/models/{model_id}` | 단일 모델 상세 |
| GET | `/api/v1/weather/status` | ASOS 서버 키·요청별 키·샘플 지원 상태(키 값은 미노출) |
| GET | `/api/v1/weather/stations` | UI용 주요 ASOS 지점 |
| POST | `/api/v1/weather/observations` | 실제 ASOS 또는 재현 가능한 sample 일자료 |
| POST | `/api/v1/predictions` | 파일 시퀀스 업로드 및 동기 예측 실행 |
| GET | `/api/v1/predictions` | 저장된 결과 목록 |
| GET | `/api/v1/predictions/{id}` | 프레임별 전체 JSON 결과 |
| GET | `/api/v1/predictions/{id}/files` | manifest·CSV·마스크 파일 목록 |
| GET | `/api/v1/predictions/{id}/files/{name}` | 개별 파일 조회 (`?download=true`로 첨부 다운로드) |
| GET | `/api/v1/predictions/{id}/bundle` | 결과 전체 ZIP 다운로드 |

### WBMS 실모델 (wbms:0.13 컨테이너)

인수받은 WBMS 실모델은 백엔드가 **호스트 러너 subprocess**로 `docker run --rm ... wbms:0.13`
을 실행해 구동합니다(docker.sock 미마운트 — 보안 결정). 테스트는 이 subprocess 경계를
mock 합니다.

| Method | Path | 용도 |
|---|---|---|
| GET | `/api/v1/wbms/status` | 이미지·번들·기상 CSV·캐시 준비 상태 |
| POST | `/api/v1/wbms/segmentation/jobs` | ② detect_water 비동기 잡 생성(CPU 씬당 약 610초) |
| GET | `/api/v1/wbms/segmentation/jobs` | 잡 목록 |
| GET | `/api/v1/wbms/segmentation/jobs/{job_id}` | 잡 상태·결과 조회 |
| POST | `/api/v1/wbms/fusion/corrections` | ④ 융합 LSTM 수위 **보정**(동기, 수 초) |

- 잡 상태는 `data/wbms_jobs/<job_id>.json` 파일이 정본이며, 산출 마스크는
  `data/wbms_runs/wb/<yyyy>/<yyyymmdd>/`에 남습니다. 같은 씬의 COMPLETE 마스크가 이미
  있으면 잡은 컨테이너 없이 즉시 `succeeded`(`cached: true`)로 반환됩니다(`force`로 재실행).
- 융합 모델은 관측일 수위의 **보정기**이지 미래 예측기가 아닙니다(`semantics:
  "same_day_correction"`). `persistence_horizon_days`를 주면 마지막 보정값의 persistence
  전개가 `method: "persistence"`로 명시되어 함께 반환됩니다.
- 60일 기상 창(T·H·PP)이 CSV 범위를 벗어나면 0 패딩 없이 422로 거부합니다. 동절기
  학습(기온 0.3~17.0°C) 범위를 벗어난 기온, 학습 수위 범위 `[0.0896, 2.415] m` 밖 입력은
  응답 `warnings`에 WARN으로 남습니다. 경로·이미지·타임아웃은 `BACKEND_WBMS_*`
  환경변수로 바꿀 수 있습니다(`backend/app/wbms/config.py`).

### WBMS v2 엔진 (wbms:v2 = wbms:0.24, 2026-12-14 전달판)

기본값은 옛 판(`wbms:0.13`) 그대로입니다. 이미지 태그를 v2 로 주면 엔진이 바뀝니다.

```bash
# 1) 이미지 올리기(전달 묶음의 이미지 tar) — wbms:0.13 은 그대로 둔다
docker load -i wbms_image_v2_20261214.tar
# 2) 기준 폴더(data/wbms_v2)와 ④ 이력(data/wbms_runs/wb_v2)을 전달 묶음에서 만든다(체크섬 확인 포함)
.venv/bin/python scripts/wbms_v2_setup.py --bundles <묶음 두 개가 풀린 폴더>
# 3) v2 로 띄운다
BACKEND_WBMS_IMAGE=wbms:v2 uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

| 환경 변수 | 뜻 | 기본 |
|---|---|---|
| `BACKEND_WBMS_IMAGE` | 태그가 `v2*` 이거나 0.20 이상이면 v2 엔진 | `wbms:0.13` |
| `BACKEND_WBMS_ENGINE` | `legacy` \| `v2` \| `auto` — 태그로 못 가릴 때만 | `auto` |
| `BACKEND_WBMS_V2_REF_DIR` | 기준 폴더(`model/`, `03_dem/`, `03_mask/`) | `data/wbms_v2` |
| `BACKEND_WBMS_V2_WB_DIR` | v2 수체 지도 폴더(④ 가 이력으로 읽는다) | `data/wbms_runs/wb_v2` |
| `BACKEND_WBMS_V2_FUSION_DIR` | ③ · ④ 작업 폴더 | 옛 폴더 이름 + `_v2` |
| `BACKEND_WBMS_CPU_RUNTIME` | CPU 실행에 쓸 도커 런타임(예: `runc`) — 기본 런타임이 `nvidia` 인데 드라이버가 어긋난 머신용 | 없음 |

compose 로 띄운 서버는 `.env` 에 `WBMS_IMAGE=wbms:v2` 한 줄을 넣고 `docker compose up -d` 합니다
(`WBMS_ENGINE`, `WBMS_CPU_RUNTIME` 도 같은 방식). 기준 폴더는 `./data/wbms_v2`, 수체 지도는 `./data/wbms_runs/wb_v2` 입니다.
`GET /api/v1/wbms/status` 의 `engine` 이 `v2`, `v2_ref_available` 이 `true` 면 켜진 것입니다.

옛 판과 달라지는 것:

- **②** Umbra 가 0.5 m 전용 모델로 돕니다(`--sensor umbra`, 전처리 영상도 0.5 m). SAR 마스크는 기준 폴더의
  `03_mask/` → 없으면 사진의 유효 범위로 만듭니다(대청 Umbra 전달 마스크와 화소 단위로 같음).
  GPU 는 빈 메모리 약 23 GB 가 있어야 쓰고, 모자라면 CPU 로 돕니다(제한 시간 7,200초).
- **③** 지점 목록이 바뀝니다: 부산 `gimhae · yangsan · hupo · jeongcheon · hagueon_in`, 대청 `daecheong · jojeongji`
  (Umbra 는 `jojeongji` 만). `gupo` · `bangsuro` 는 더 내지 않습니다. 모듈이 내는 `water_area_km2` 는 장면 전체 면적이라,
  기록의 `water_area_km2` 에는 지점 창 면적(창 안 물 화소 수 × 화소 넓이, `area_scope: "window"`)을 적고 장면 전체 값은
  `scene_water_area_km2` 로 따로 둡니다. ICEYE 는 `pre_path` 로 넣은 사진 옆에 `<이름>_lsmap.tif` 가 있으면 가림 화소를 빼고 읽습니다.
- **④** 융합 LSTM 이 아니라 **게이트 보정**(`Correct.py`)입니다. 같은 지구 · 같은 위성 묶음의 지난 수체 지도를 이력으로 읽고
  그날 수위계 값(WAMIS, 바깥 통신 필요)으로 옮깁니다. 장면 파이프라인의 수위 단계가 함께 돌리며, 실패하면 ③ 판독 수위만 남기고
  경고를 적습니다. 산출은 관측소 EL 이라 하천 지점은 수위표 읽음값(EL − 영점 표고)으로 옮겨 적습니다(`corrected_basis`).
  `POST /wbms/fusion/corrections` 는 v2 서버에서 409 입니다.
- **올린 사진의 메타** v2 의 ② 는 사진 옆 `<이름>_meta.json` 에 궤도 번호 · 궤도 방향 · 촬영일 · 좌상단 좌표 · 화소 간격이
  모두 있어야 끝까지 돕니다. `pre_file` 로 올린 사진처럼 이 값이 없는 메타는 등록 단계가 채웁니다: 좌상단 좌표와 화소 간격은
  사진 격자에서 읽고, 궤도 번호는 `NA`, 궤도 방향은 `UNKNOWN`(모름)으로 적습니다. 이미 있는 값은 건드리지 않습니다.
  궤도 값은 계산에 쓰이지 않고 산출 메타로만 넘어갑니다.
- 면적만 쓰는 장면(대청 Umbra 2026-09-25)은 수위를 내지 않고 ④ 이력에도 넣지 않습니다(`catalog.json` 의 `gate_exclude`).
- v2 기록(`engine: "v2"`)은 지점 창과 판독 방식이 달라 옛 기록과 원 수위 · 면적을 나란히 비교할 수 없고, 옛 기록의 보정값도 물려받지 않습니다.

`GET /api/v1/wbms/status` 의 `engine`, `v2_ref_available`, `v2_ref_problems`, `level_correction` 으로 지금 상태를 봅니다.

`POST /predictions`는 multipart form입니다. `files`의 전달 순서가 시간 순서이며 한 NPY에
`[T,H,W]` 전체 시퀀스를 담을 수도 있습니다. PNG/TIFF 여러 장을 보낼 수도 있습니다.

주요 필드:

- `model_id`: `persistence`, `irregular-area-trend`, `weather-morphology` 또는 플러그인 ID
- `horizon_steps`: 미래 프레임 수
- `threshold`: 입력 확률 마스크 및 모델 출력 확률의 이진화 기준
- `pixel_area_m2`: 면적 계산용 픽셀 하나의 실제 면적
- `source_dates_json`: 입력 프레임과 1:1인 ISO 날짜 JSON 배열
- `target_dates_json`: 선택적 미래 날짜 배열. 없으면 마지막 입력일부터 일 단위 생성
- `weather_json`: `[{"date":"2026-08-01","precipitation_mm":35.2,...}]`
- `historical_water_levels_json`: 입력과 1:1인 수위(m) 또는 `null` JSON 배열
- `water_level_config_json`: 모델이 수위를 내지 않을 때만 쓰는 명시적 면적-수위 보정
- `model_options_json`: 선택 모델 전용 옵션 객체
- `caution_pct`, `risk_pct`: 면적 변화 기반 후처리 임계값. 결과에 `rule_based: true`가 붙음

### 내장 다중시점 기준선

`irregular-area-trend`는 모든 입력 마스크의 수체 픽셀 수를 실제 `source_dates_json` 일수에
맞춰 로그 선형 적합합니다. 목표 날짜의 강수가 있으면 감쇠 메모리 규칙으로 목표 면적을
보정하고, 일별·전체 변화 상한을 적용한 뒤 마지막 경계를 확장·축소합니다. 주요 옵션은
`max_daily_area_change_pct`, `max_total_area_change_pct`,
`rainfall_response_pct_per_20mm`, `rainfall_memory_decay`입니다. 응답의
`adapter_metadata`에 사용 관측 수, 적합 일 변화율, 날짜별 추세·강수 보정·상한 여부가 남습니다.
이는 희소 데이터의 API/EDA 연결을 점검하는 비학습 기준선이며 수문·유량·경계 물리를 예측하는
검증 모델이 아닙니다.

예시:

```bash
curl -X POST http://localhost:8000/api/v1/predictions \
  -F 'files=@mask_20260801.npy' \
  -F 'files=@mask_20260802.png' \
  -F 'model_id=weather-morphology' \
  -F 'horizon_steps=2' \
  -F 'pixel_area_m2=9' \
  -F 'source_dates_json=["2026-08-01","2026-08-02"]' \
  -F 'weather_json=[{"date":"2026-08-03","precipitation_mm":40},{"date":"2026-08-04","precipitation_mm":0}]'
```

ASOS는 D-1까지의 **관측 자료**이며 미래예보가 아닙니다. `weather/observations`에서 받은
`rows`는 학습·분석용 과거 기상 특징 또는 모델 입력으로 그대로 전달할 수 있습니다.
실자료는 `KMA_API_KEY` 환경변수를 설정하고 `source=asos`를 사용합니다. 화면 시연은
`source=sample`을 사용합니다. 환경변수 대신 observations JSON에 `service_key`를 전달하면
해당 요청에만 우선 적용됩니다. 키가 없을 때 ASOS 요청은 `KMA_API_KEY_REQUIRED` 코드와
샘플 fallback 가능 여부를 포함한 구조화된 `503` 응답을 반환합니다.

## 실제 모델 교체

환경변수에 `package.module:ClassOrFactory`를 쉼표로 등록합니다.

```bash
export PREDICTOR_PLUGINS='my_models.convlstm:ConvLSTMAdapter'
uvicorn backend.app.main:app --port 8000
```

최소 구현 예시:

```python
import numpy as np
from backend.app.adapters import PredictionAdapter, PredictionOutput
from backend.app.schemas import ModelInfo


class ConvLSTMAdapter(PredictionAdapter):
    def __init__(self):
        self.model = load_model_once()

    @property
    def info(self):
        return ModelInfo(
            id="convlstm-v1",
            name="ConvLSTM",
            version="1.0.0",
            description="Project checkpoint",
            min_frames=3,
            supports_weather=True,
            produces_water_level=False,
            options={"checkpoint": "model.keras"},
        )

    def predict(self, frames, weather, request):
        # frames: [T,H,W], weather: JSON-compatible rows
        probabilities = self.model_predict(frames, weather, request.horizon_steps)
        return PredictionOutput(
            masks=np.asarray(probabilities),
            metadata={"checkpoint": "model.keras"},
        )
```

어댑터의 `masks`는 `[horizon,H,W]`여야 합니다. 확률값이면 요청의 `threshold`로 공통
이진화됩니다. 자체 수위 모델은 `water_levels_m`를 horizon 길이로 함께 반환할 수 있습니다.
플러그인 로딩 실패는 서버 전체를 중단하지 않고 `/health`의 `plugin_errors`에 노출됩니다.

## 결과 의미

- `water_area_*`: 마스크 픽셀 수와 `pixel_area_m2`로 계산한 값
- `water_level_m`: 모델이 반환했거나 사용자가 보정식을 명시한 경우에만 존재
- `risk`: 최신 관측 면적 대비 변화율 규칙 (`normal`, `caution`, `flood_risk`, `drought_risk`)
- `rule_based: true`: 위험값이 학습 모델 출력이 아닌 후처리임을 명시
- GeoTIFF 입력들의 CRS/transform/grid가 같으면 출력 GeoTIFF에 공간정보를 유지

이 백엔드는 수체 마스크를 실제 수위로 자동 간주하지 않습니다. 실제 수위를 쓰려면 모델이
직접 수위를 출력하거나 현장 기준으로 보정한 `water_level_config_json`을 제공해야 합니다.
모델(관측 수위가 있는 persistence 포함)이 수위를 반환하면 그 값이 우선하며, 보정식은 모델
수위가 없는 경우에만 적용됩니다.

## 지역 레지스트리와 지상 수위계 시계열 예측 (`regions` 태그, 2026-09-08)

위성 관측은 지점당 수 시점뿐이라 시계열 예측을 학습·검증할 표본이 되지 않습니다. 이
계층은 지역 레지스트리(`regions/<id>/`, 운영 중 추가분은 `REGIONS_USER_DIR`)의 **수위계
일 시계열**로 지점×예측일수(1..30)마다 모델을 고르고 시험 연도 오차를 보고합니다.

- 규율: 시간 분할 → 검증 연도별 폴드(rolling origin)에서 persistence 대비 MSE 비율 평균이
  최소인 후보 선택 → 학습+검증 재적합 → **시험 연도**(학습·선택 미사용) 오차 보고 → 전체
  자료로 배포 파라미터 적합. `persistence`는 skill 기준선일 뿐 후보가 아닙니다.
- 내장 예측기: `climatology`, `ridge_ar`, `seasonal_anomaly_ar`, `mean_reversion`, `analog_knn`,
  `ensemble_mean`. 새 모델은 `GaugeForecaster`를 구현해 `GAUGE_FORECASTER_PLUGINS`로 등록합니다.
- 전망(`GET …/forecast?as_of=`)은 원점까지의 관측만 쓰고, 원점이 시험 연도 안이면 시험을
  보지 않은 파라미터를 씁니다. 밴드는 검증 잔차의 경험적 산포이지 신뢰구간이 아닙니다.
- 데이터 입력: `POST /regions`(지역 정의), `POST /regions/{id}/gauge/{지점}/series`(JSON) 또는
  `…/series/file`(CSV), 그다음 `POST /regions/{id}/gauge/train`.

수체 탐지 쪽은 `GET /segmenters`가 교체 가능한 어댑터(`SegmentationAdapter`,
`SEGMENTER_PLUGINS`)와 각 어댑터가 받는 센서·테스트베드(`backend/app/wbms/catalog.json`)를
보여 줍니다. 인도 WBMS 도커 모델이 첫 내장 어댑터입니다.
