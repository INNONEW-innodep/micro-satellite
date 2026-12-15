#!/usr/bin/env python3
"""Chronos-2(미리 학습된 시계열 Transformer)를 **학습 없이** 적용한 수위 예측 실험(+ 선택: 우리 자료로 미세조정).

지금 모델과 같은 원점·같은 정답·같은 채점으로 잰다(시험 연도와 검증 연도별 폴드). 배포 후보가 아니며
지역 산출물(``regions/<id>/models/gauge/*.json``)과 자동 선택은 건드리지 않는다. 결과는 문서 폴더에만 쓴다.

단계가 나뉜다(``finetune`` 은 선택).

1. ``predict`` — torch 와 chronos-forecasting 이 있는 **별도 환경**에서 예측만 만들어 npz 로 둔다
   (저장소 실행 환경에는 torch 를 넣지 않는다).
2. ``score`` — numpy 만으로 채점하고, 저장된 지금 모델의 성적과 나란히 놓는다.
3. ``finetune`` — (선택) 검증 기간 끝까지의 27지점 수위로 가중치를 조금 더 학습해 폴더에 둔다. 그 폴더를
   ``predict --model <폴더> --label uni_ft`` 로 넘기면 같은 방식으로 채점된다. 시험 연도 자료는 학습에 쓰지 않는다.

    python3 -m venv <환경> && <환경>/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    <환경>/bin/pip install chronos-forecasting
    <환경>/bin/python scripts/eval_chronos2_zero_shot.py predict --variant uni --window test --pred-dir <폴더>
    <환경>/bin/python scripts/eval_chronos2_zero_shot.py predict --variant uni --window val --pred-dir <폴더>
    .venv/bin/python scripts/eval_chronos2_zero_shot.py score --pred-dir <폴더>

변형(variant)

- ``uni``               수위 이력만
- ``past_cov``          + 원점까지의 강수·기온(지역 대표 관측소)
- ``future_rain``       + 원점 이후 **실측** 강수를 예보로 간주(완전 예보 가정 — 이득의 상한, 실시간에는 쓸 수 없다)
- ``region_joint``      같은 지역의 지점들을 한 묶음으로 함께 예측(상류·하류 지점의 수위를 서로 본다)
- ``region_joint_cov``  위 + 원점까지의 강수·기온

입력은 지금 모델과 같은 ``DailySeries.filled``(결측 선형 보간)이고 정답은 ``y`` 에서만 읽는다. 점 예측은 0.5 분위(중앙값)다.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.gauge.forecasters import DailySeries
from backend.app.gauge.regions import RegionRegistry
from backend.app.gauge.training import (
    Split,
    _clean,
    _skill,
    load_artifacts,
    metrics,
    origins_for_targets,
    validation_folds,
)

EXPERIMENT_SCHEMA = "watercast.gauge.experiment.chronos2_zero_shot/1"
DEFAULT_MODEL = "amazon/chronos-2"
DEFAULT_OUT = ROOT / "docs" / "presentation" / "data" / "chronos2_zero_shot_experiment.json"
VARIANTS = ("uni", "past_cov", "future_rain", "region_joint", "region_joint_cov")
HORIZON_MAX = 30
REPORT_HORIZONS: tuple[int, ...] = (1, 3, 5, 7, 10, 14, 30)
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
MIN_CONTEXT = 60  # 이보다 이력이 짧은 원점은 예측하지 않는다(채점에서 빠진다)
COVARIATES = ("rain_mm", "temp_c")
RIDGE_FUTURE_MODELS = ("ridge_arx", "future_3d", "future_all")  # experiments/future_rain.json 의 모델 이름

NOTES_KO = [
    "Chronos-2 는 우리 자료로 학습하지 않았다(가중치 그대로). 원점마다 그날까지의 이력만 넣고 30일 앞까지 한 번에 받았다.",
    "원점·정답·직전값 유지 기준선은 배포 학습과 같다(origins_for_targets, 정답은 y, 입력은 filled). 직전값 유지 MSE 가 저장된 값과 같은지 채점 때 확인한다.",
    "skill = 1 − MSE/MSE_persistence. 검증 비율 = 검증 연도별 MSE/MSE_persistence 의 평균(배포 선택 규칙과 같은 값).",
    "'후보로 넣었다면' 줄은 검증 비율이 지금 선택된 모델보다 작은 칸에서만 Chronos-2 로 바꿨다고 가정하고 시험 값을 다시 센 것이다. 시험 값으로 고르지 않았다.",
    "future_rain 은 실측 미래 강수를 예보로 본 것이라 상한이다. 실시간 전망에서는 쓸 수 없다.",
    "future_rain_vs_ridge_future 는 같은 가정으로 앞서 해 둔 릿지 실험(experiments/future_rain.json)과 나란히 놓은 것이다. 시험 원점이 같은 지점만 넣었다.",
    "공식 성능 수치(evaluation.json, 화면의 선택 모델·개선율, 공인시험 값)에는 이 실험이 들어가지 않는다.",
]


# --------------------------------------------------------------------------- 자료


def load_regions(regions_dir: Path, region_ids: Sequence[str] | None) -> list[dict[str, Any]]:
    """내장 지역만 읽는다(사용자 사본은 보지 않는다 — 저장된 산출물과 같은 자료여야 한다)."""

    registry = RegionRegistry(Path(regions_dir), Path(tempfile.mkdtemp(prefix="chronos2_empty_user_")))
    ids = list(region_ids or sorted(p.name for p in Path(regions_dir).iterdir() if (p / "region.json").is_file()))
    out: list[dict[str, Any]] = []
    for region_id in ids:
        record = registry.get(region_id)
        series_set = registry.load_series(region_id)
        artifacts = load_artifacts(record.artifacts_dir)
        stations = [s for s in series_set.stations if s.id in artifacts]
        if not stations:
            continue
        out.append({
            "id": region_id,
            "name": record.name,
            "series_set": series_set,
            "artifacts": artifacts,
            "stations": stations,
            "ridge_future": load_ridge_future(Path(record.artifacts_dir)),
        })
    return out


def load_ridge_future(artifacts_dir: Path) -> dict[str, Any]:
    """앞서 해 둔 '강수 완전 예보 가정' 릿지 실험(experiments/future_rain.json)의 지점별 값. 없으면 빈 사전."""

    path = artifacts_dir / "experiments" / "future_rain.json"
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")).get("stations") or {})


def station_key(region_id: str, station_id: str) -> str:
    return f"{region_id}|{station_id}"


def window_origins(series: DailySeries, start: np.datetime64, end: np.datetime64) -> np.ndarray:
    """목표일이 [start, end] 에 드는 (원점, 예측일수) 조합을 모두 덮는 연속 원점."""

    lo = int((start - series.dates[0]).astype(int)) - HORIZON_MAX
    hi = int((end - series.dates[0]).astype(int)) - 1
    lo = max(lo, MIN_CONTEXT - 1)
    hi = min(hi, series.n - 2)
    return np.arange(lo, hi + 1) if hi >= lo else np.zeros(0, dtype=int)


def _window_bounds(split: Split, window: str) -> tuple[np.datetime64, np.datetime64]:
    return (split.test_start, split.test_end) if window == "test" else (split.val_start, split.val_end)


def _tail(values: np.ndarray, origin: int, context: int) -> np.ndarray:
    return np.asarray(values[max(0, origin + 1 - context) : origin + 1], dtype=np.float32)


def _future(values: np.ndarray, origin: int) -> np.ndarray:
    out = np.full(HORIZON_MAX, np.nan, dtype=np.float32)
    chunk = values[origin + 1 : origin + 1 + HORIZON_MAX]
    out[: chunk.shape[0]] = chunk
    return out


def station_tasks(series: DailySeries, origins: np.ndarray, variant: str, context: int) -> list[Any]:
    tasks: list[Any] = []
    for origin in origins:
        target = _tail(series.filled, int(origin), context)
        if variant == "uni":
            tasks.append({"target": target})
            continue
        item: dict[str, Any] = {"target": target, "past_covariates": {name: _tail(series.exog[name], int(origin), context) for name in COVARIATES}}
        if variant == "future_rain":
            item["future_covariates"] = {"rain_mm": _future(series.exog["rain_mm"], int(origin))}
        tasks.append(item)
    return tasks


def region_tasks(region: Mapping[str, Any], window: str, variant: str, context: int) -> tuple[list[Any], list[np.datetime64], list[str]]:
    """지역의 지점들을 날짜로 맞춰 (지점 수, 길이) 묶음으로 만든다. 이력이 늦게 시작한 지점은 앞을 NaN 으로 채운다."""

    series_set = region["series_set"]
    ids = [s.id for s in region["stations"]]
    split = Split.from_mapping(region["artifacts"][ids[0]]["split"])
    start, end = _window_bounds(split, window)
    first = min(series_set.series[i].dates[0] for i in ids)
    last = min(series_set.series[i].dates[-1] for i in ids)
    lo = max(start - np.timedelta64(HORIZON_MAX, "D"), first + np.timedelta64(MIN_CONTEXT - 1, "D"))
    hi = min(end - np.timedelta64(1, "D"), last - np.timedelta64(1, "D"))
    days = [lo + np.timedelta64(k, "D") for k in range(int((hi - lo).astype(int)) + 1)] if hi >= lo else []
    ref = series_set.series[ids[0]]
    tasks: list[Any] = []
    for day in days:
        length = min(context, int((day - first).astype(int)) + 1)
        rows = np.full((len(ids), length), np.nan, dtype=np.float32)
        for row, station_id in enumerate(ids):
            series = series_set.series[station_id]
            origin = int((day - series.dates[0]).astype(int))
            if origin < 0:
                continue
            chunk = _tail(series.filled, origin, length)
            rows[row, length - chunk.shape[0] :] = chunk
        item: dict[str, Any] = {"target": rows}
        if variant == "region_joint_cov":
            origin = int((day - ref.dates[0]).astype(int))
            cov = {}
            for name in COVARIATES:
                chunk = _tail(ref.exog[name], origin, length)
                padded = np.full(length, np.nan, dtype=np.float32)
                padded[length - chunk.shape[0] :] = chunk
                cov[name] = padded
            item["past_covariates"] = cov
        tasks.append(item)
    return tasks, days, ids


# --------------------------------------------------------------------------- 예측


def load_pipeline(model: str, device: str) -> Any:
    from chronos import BaseChronosPipeline, Chronos2Pipeline

    # LoRA 로 미세조정한 폴더(adapter_config.json)는 Chronos-2 쪽 로더만 읽는다
    if (Path(model) / "adapter_config.json").is_file():
        return Chronos2Pipeline.from_pretrained(model, device_map=device)
    return BaseChronosPipeline.from_pretrained(model, device_map=device)


def run_predict(args: argparse.Namespace) -> int:
    import torch
    from chronos import __version__ as chronos_version

    if args.threads:
        torch.set_num_threads(int(args.threads))
    started = time.time()
    pipeline = load_pipeline(args.model, args.device)
    quantile_levels = list(QUANTILES)
    # 같은 묶음의 창끼리 정보를 나누지 않는다 — 뒤 원점의 이력에는 앞 원점의 정답이 들어 있다
    options: dict[str, Any] = {"cross_learning": False}
    if type(pipeline).__name__ == "Chronos3Pipeline":
        options["clip_nonnegative"] = False  # 기준면에 따라 수위가 음수인 지점이 있다

    def forecast(tasks: list[Any]) -> list[np.ndarray]:
        """작업마다 (지점 수, 예측일수, 분위 수) 배열."""

        out: list[np.ndarray] = []
        chunk = int(args.chunk)
        for begin in range(0, len(tasks), chunk):
            quantiles, _ = pipeline.predict_quantiles(
                tasks[begin : begin + chunk],
                prediction_length=HORIZON_MAX,
                quantile_levels=quantile_levels,
                batch_size=int(args.batch),
                context_length=int(args.context),
                **options,
            )
            out.extend(np.asarray(q.detach().cpu().numpy(), dtype=np.float32) for q in quantiles)
            print(f"  {min(begin + chunk, len(tasks))}/{len(tasks)}  {time.time() - started:.0f}s", flush=True)
        return out

    regions = load_regions(Path(args.regions_dir), args.region)
    arrays: dict[str, np.ndarray] = {}
    n_tasks = 0
    for region in regions:
        series_set = region["series_set"]
        print(f"[{region['id']}] {args.variant} {args.window}", flush=True)
        if args.variant.startswith("region_joint"):
            tasks, days, ids = region_tasks(region, args.window, args.variant, int(args.context))
            if not tasks:
                continue
            n_tasks += len(tasks)
            stacked = np.stack(forecast(tasks))  # (원점 수, 지점 수, 예측일수, 분위 수)
            for row, station_id in enumerate(ids):
                series = series_set.series[station_id]
                origins = np.array([int((day - series.dates[0]).astype(int)) for day in days], dtype=np.int64)
                keep = origins >= MIN_CONTEXT - 1
                key = station_key(region["id"], station_id)
                arrays[f"{key}|origins"] = origins[keep]
                arrays[f"{key}|q"] = stacked[keep, row]
            continue
        for station in region["stations"]:
            series = series_set.series[station.id]
            split = Split.from_mapping(region["artifacts"][station.id]["split"])
            origins = window_origins(series, *_window_bounds(split, args.window))
            if origins.shape[0] == 0:
                continue
            tasks = station_tasks(series, origins, args.variant, int(args.context))
            n_tasks += len(tasks)
            preds = forecast(tasks)
            key = station_key(region["id"], station.id)
            arrays[f"{key}|origins"] = origins.astype(np.int64)
            arrays[f"{key}|q"] = np.stack([p[0] for p in preds])  # (원점 수, 예측일수, 분위 수)
    meta = {
        "model": args.model,
        "pipeline": type(pipeline).__name__,
        "predict_options": options,
        "chronos_forecasting": chronos_version,
        "torch": torch.__version__,
        "device": args.device,
        "threads": torch.get_num_threads(),
        "variant": args.variant,
        "label": args.label,
        "window": args.window,
        "context": int(args.context),
        "batch": int(args.batch),
        "quantiles": list(QUANTILES),
        "horizon_max": HORIZON_MAX,
        "n_tasks": n_tasks,
        "n_parameters": int(sum(p.numel() for p in pipeline.model.parameters())),
        "elapsed_s": round(time.time() - started, 1),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    pred_dir = Path(args.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if args.model == DEFAULT_MODEL else "__" + (args.label or args.model.rstrip("/").split("/")[-1])
    target = pred_dir / f"{args.variant}__ctx{int(args.context)}__{args.window}{tag}.npz"
    np.savez_compressed(target, __meta__=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)
    print(f"saved {target}  tasks {n_tasks}  {meta['elapsed_s']}s", flush=True)
    return 0


# --------------------------------------------------------------------------- 미세조정(선택)


def run_finetune(args: argparse.Namespace) -> int:
    """검증 기간 끝(시험 연도 직전)까지의 지점별 수위로 한 모델을 더 학습한다. 시험 연도는 넣지 않는다."""

    import torch

    if args.threads:
        torch.set_num_threads(int(args.threads))
    started = time.time()
    pipeline = load_pipeline(args.model, args.device)
    inputs: list[Any] = []
    for region in load_regions(Path(args.regions_dir), args.region):
        for station in region["stations"]:
            series = region["series_set"].series[station.id]
            split = Split.from_mapping(region["artifacts"][station.id]["split"])
            last = int((split.val_end - series.dates[0]).astype(int))
            item: dict[str, Any] = {"target": np.asarray(series.filled[: last + 1], dtype=np.float32)}
            if args.variant == "past_cov":
                item["past_covariates"] = {name: np.asarray(series.exog[name][: last + 1], dtype=np.float32) for name in COVARIATES}
            inputs.append(item)
    learning_rate = float(args.lr) if args.lr else (1e-5 if args.mode == "lora" else 1e-6)
    pipeline.fit(
        inputs,
        prediction_length=HORIZON_MAX,
        finetune_mode=args.mode,
        context_length=int(args.context),
        learning_rate=learning_rate,
        num_steps=int(args.steps),
        batch_size=int(args.batch),
        output_dir=Path(args.out_dir),
        seed=int(args.seed),
    )
    meta = {
        "base_model": args.model,
        "mode": args.mode,
        "variant": args.variant,
        "train_until": "val_end",
        "n_series": len(inputs),
        "context": int(args.context),
        "steps": int(args.steps),
        "batch": int(args.batch),
        "learning_rate": learning_rate,
        "seed": int(args.seed),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "elapsed_s": round(time.time() - started, 1),
    }
    (Path(args.out_dir) / "finetune_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {Path(args.out_dir) / 'finetuned-ckpt'}  {meta['elapsed_s']}s", flush=True)
    return 0


# --------------------------------------------------------------------------- 채점


class Run:
    def __init__(self, path: Path) -> None:
        data = np.load(path, allow_pickle=False)
        self.meta: dict[str, Any] = json.loads(str(data["__meta__"]))
        self.label = self.meta["variant"] if int(self.meta["context"]) == 2048 else f"{self.meta['variant']}@{self.meta['context']}"
        if self.meta.get("label"):
            self.label = self.meta["label"]
        elif self.meta["model"] != DEFAULT_MODEL:
            self.label = self.meta["model"].rstrip("/").split("/")[-1] + ":" + self.label
        self.window: str = self.meta["window"]
        self.origins = {k[: -len("|origins")]: data[k] for k in data.files if k.endswith("|origins")}
        self.q = {k[: -len("|q")]: data[k] for k in data.files if k.endswith("|q")}

    def lookup(self, key: str, origins: np.ndarray, horizon: int) -> np.ndarray:
        """원점들의 (분위 수,) 예측. 예측이 없는 원점은 NaN."""

        out = np.full((origins.shape[0], len(QUANTILES)), np.nan, dtype=np.float64)
        have = self.origins.get(key)
        if have is None or have.shape[0] == 0:
            return out
        rows = origins - int(have[0])
        ok = (rows >= 0) & (rows < have.shape[0])
        if ok.any() and not np.array_equal(have[rows[ok]], origins[ok]):
            raise ValueError(f"{key}: 저장된 원점이 연속이 아닙니다")
        out[ok] = self.q[key][rows[ok], horizon - 1, :]
        return out


def _coverage(q: np.ndarray, truth: np.ndarray) -> float | None:
    ok = ~(np.isnan(q[:, 0]) | np.isnan(truth))
    if not ok.any():
        return None
    return float(np.mean((truth[ok] >= q[ok, 0]) & (truth[ok] <= q[ok, 2])))


def score_station(
    series: DailySeries,
    artifact: Mapping[str, Any],
    key: str,
    runs: Sequence[Run],
    ridge_future: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    split = Split.from_mapping(artifact["split"])
    mid = QUANTILES.index(0.5)
    out: dict[str, Any] = {}
    for horizon in REPORT_HORIZONS:
        block = artifact["horizons"][str(horizon)]
        test_origins = origins_for_targets(series, horizon, split.test_start, split.test_end)
        truth = series.y[test_origins + horizon]
        persistence = metrics(series.filled[test_origins], truth)
        stored = block["test_baselines"]["persistence"]
        if persistence["n"] != stored["n"] or abs(persistence["mse"] - stored["mse"]) > 1e-9:
            raise ValueError(f"{key} D+{horizon}: 직전값 유지 MSE 가 저장된 값과 다릅니다 — 자료나 분할이 학습 때와 다릅니다")
        families = {fid: fam for fid, fam in (block.get("families") or {}).items() if "test" in fam and fid != "persistence"}
        selected_id = block["forecaster_id"]
        best_id = min(families, key=lambda fid: families[fid]["test"]["mse"])
        entry: dict[str, Any] = {
            "n_test": persistence["n"],
            "persistence_test_mse": persistence["mse"],
            "selected": {
                "forecaster_id": selected_id,
                "test_mse": block["test"]["mse"],
                "skill": block.get("skill_vs_persistence"),
                "val_ratio": families[selected_id]["val"]["ratio_vs_persistence_mean"],
            },
            "best_family_on_test": {"forecaster_id": best_id, "test_mse": families[best_id]["test"]["mse"], "skill": families[best_id].get("skill_vs_persistence")},
            "family_test_mse": {fid: fam["test"]["mse"] for fid, fam in families.items()},
            "chronos": {},
        }
        # 같은 시험 원점으로 잰 값일 때만 나란히 놓는다(직전값 유지 MSE 가 같아야 한다)
        ridge = ((ridge_future or {}).get("horizons") or {}).get(str(horizon), {}).get("models") or {}
        if ridge and abs(ridge["persistence"]["mse"] - persistence["mse"]) <= 1e-9:
            entry["ridge_future_experiment"] = {name: ridge[name]["mse"] for name in RIDGE_FUTURE_MODELS if name in ridge}
        folds = validation_folds(series, split, horizon)
        for run in runs:
            slot = entry["chronos"].setdefault(run.label, {})
            if run.window == "test":
                q = run.lookup(key, test_origins, horizon)
                score = metrics(q[:, mid], truth)
                if score["n"] != persistence["n"]:
                    raise ValueError(f"{key} D+{horizon} {run.label}: 시험 원점 {persistence['n']}개 중 {score['n']}개만 예측이 있습니다")
                score["skill"] = _skill(score["mse"], persistence["mse"])
                score["coverage_10_90"] = _coverage(q, truth)
                slot["test"] = score
            else:
                ratios: list[float] = []
                squares: list[float] = []
                for _train, val_origins in folds:
                    val_truth = series.y[val_origins + horizon]
                    q = run.lookup(key, val_origins, horizon)
                    score = metrics(q[:, mid], val_truth)
                    if score["n"] != int(val_origins.shape[0]):
                        raise ValueError(f"{key} D+{horizon} {run.label}: 검증 원점 일부에 예측이 없습니다")
                    base = metrics(series.filled[val_origins], val_truth)["mse"]
                    ratios.append(score["mse"] / base if base > 0 else 1.0)
                    squares.extend(((val_truth - q[:, mid]) ** 2).tolist())
                if ratios:
                    slot["val"] = {"n_folds": len(ratios), "n": len(squares), "mse": float(np.mean(squares)), "ratio_vs_persistence_mean": float(np.mean(ratios)), "ratio_vs_persistence_by_fold": ratios}
        out[str(horizon)] = entry
    return out


def _median(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.median(clean) if clean else None


def summarize(stations: Mapping[str, Mapping[str, Any]], labels: Sequence[str]) -> dict[str, Any]:
    by_horizon: dict[str, Any] = {}
    for horizon in REPORT_HORIZONS:
        cells = [(key, st, st["horizons"][str(horizon)]) for key, st in stations.items()]
        row: dict[str, Any] = {
            "n_stations": len(cells),
            "selected_median_skill": _median([c["selected"]["skill"] for _, _, c in cells]),
            "selected_median_rmse": _median([math.sqrt(c["selected"]["test_mse"]) for _, _, c in cells]),
            "variants": {},
        }
        for label in labels:
            have = [(st, c, c["chronos"].get(label, {}).get("test")) for _, st, c in cells]
            have = [(st, c, t) for st, c, t in have if t]
            if not have:
                continue
            ranks = [1 + sum(1 for mse in c["family_test_mse"].values() if mse < t["mse"]) for _, c, t in have]
            slot: dict[str, Any] = {
                "n_stations": len(have),
                "median_skill": _median([t["skill"] for _, _, t in have]),
                "median_rmse": _median([t["rmse"] for _, _, t in have]),
                "beats_persistence": sum(1 for _, _, t in have if t["skill"] is not None and t["skill"] > 0),
                "beats_selected": sum(1 for _, c, t in have if t["mse"] < c["selected"]["test_mse"]),
                "beats_every_family": sum(1 for _, c, t in have if t["mse"] < c["best_family_on_test"]["test_mse"]),
                "median_rank_among_families": _median(ranks),
                "n_families_compared": _median([len(c["family_test_mse"]) for _, c, _ in have]),
                "median_coverage_10_90": _median([t.get("coverage_10_90") for _, _, t in have]),
                "by_terrain": {},
            }
            for terrain in sorted({st["terrain"] for st, _, _ in have}):
                sub = [(c, t) for st, c, t in have if st["terrain"] == terrain]
                slot["by_terrain"][terrain] = {
                    "n_stations": len(sub),
                    "median_skill": _median([t["skill"] for _, t in sub]),
                    "selected_median_skill": _median([c["selected"]["skill"] for c, _ in sub]),
                    "beats_selected": sum(1 for c, t in sub if t["mse"] < c["selected"]["test_mse"]),
                }
            by_horizon_val = [c["chronos"].get(label, {}).get("val") for _, _, c in cells]
            if any(by_horizon_val):
                slot["median_val_ratio"] = _median([v["ratio_vs_persistence_mean"] for v in by_horizon_val if v])
                slot["selected_median_val_ratio"] = _median([c["selected"]["val_ratio"] for _, _, c in cells])
            row["variants"][label] = slot
        by_horizon[str(horizon)] = row

    # 후보로 넣었다면: 검증 비율이 지금 선택보다 작은 칸만 Chronos-2 로 바꾼다(시험 값은 보지 않는다)
    pool: dict[str, Any] = {}
    for label in labels:
        switched = better = worse = total = 0
        before: list[float] = []
        after: list[float] = []
        per_horizon: dict[str, Any] = {}
        for horizon in REPORT_HORIZONS:
            h_before: list[float] = []
            h_after: list[float] = []
            h_switched = h_better = h_worse = 0
            for st in stations.values():
                cell = st["horizons"][str(horizon)]
                run = cell["chronos"].get(label, {})
                if "val" not in run or "test" not in run:
                    continue
                total += 1
                base = cell["persistence_test_mse"]
                old = cell["selected"]["test_mse"]
                new = old
                if run["val"]["ratio_vs_persistence_mean"] < cell["selected"]["val_ratio"]:
                    switched += 1
                    h_switched += 1
                    new = run["test"]["mse"]
                    h_better += int(new < old)
                    h_worse += int(new > old)
                h_before.append(1.0 - old / base)
                h_after.append(1.0 - new / base)
            before.extend(h_before)
            after.extend(h_after)
            better += h_better
            worse += h_worse
            if h_before:
                per_horizon[str(horizon)] = {
                    "cells": len(h_before),
                    "switched": h_switched,
                    "switched_better_on_test": h_better,
                    "switched_worse_on_test": h_worse,
                    "median_skill_before": _median(h_before),
                    "median_skill_after": _median(h_after),
                    "mean_skill_before": float(np.mean(h_before)),
                    "mean_skill_after": float(np.mean(h_after)),
                }
        if total:
            pool[label] = {
                "cells": total,
                "switched": switched,
                "switched_better_on_test": better,
                "switched_worse_on_test": worse,
                "median_skill_before": _median(before),
                "median_skill_after": _median(after),
                "mean_skill_before": float(np.mean(before)),
                "mean_skill_after": float(np.mean(after)),
                "by_horizon": per_horizon,
            }
    # 앞으로의 비를 안다고 가정했을 때: 같은 가정의 릿지 실험과 나란히(두 값이 다 있는 지점만)
    future: dict[str, Any] = {}
    for horizon in REPORT_HORIZONS:
        both = [
            cell
            for cell in (st["horizons"][str(horizon)] for st in stations.values())
            if "future_all" in cell.get("ridge_future_experiment", {}) and "test" in cell["chronos"].get("future_rain", {})
        ]
        if not both:
            continue
        slot = {"n_stations": len(both)}
        for name in RIDGE_FUTURE_MODELS:
            field = "ridge_arx_median_skill" if name == "ridge_arx" else f"ridge_{name}_median_skill"
            slot[field] = _median([1.0 - c["ridge_future_experiment"][name] / c["persistence_test_mse"] for c in both if name in c["ridge_future_experiment"]])
        for label in ("uni", "future_rain"):
            slot[f"chronos_{label}_median_skill"] = _median([c["chronos"].get(label, {}).get("test", {}).get("skill") for c in both])
        slot["ridge_future_all_median_rmse"] = _median([math.sqrt(c["ridge_future_experiment"]["future_all"]) for c in both])
        slot["chronos_future_rain_median_rmse"] = _median([c["chronos"]["future_rain"]["test"]["rmse"] for c in both])
        slot["chronos_future_rain_beats_ridge_future_all"] = sum(
            1 for c in both if c["chronos"]["future_rain"]["test"]["mse"] < c["ridge_future_experiment"]["future_all"]
        )
        future[str(horizon)] = slot
    return {"by_horizon": by_horizon, "if_added_to_pool": pool, "future_rain_vs_ridge_future": future}


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f} %"


def print_tables(payload: Mapping[str, Any]) -> None:
    summary = payload["summary"]
    labels = payload["labels"]
    print("\n## 시험 연도 — 직전값 유지 대비 개선율 중앙값")
    print("| 예측일수 | 지금 선택 | " + " | ".join(labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for horizon in REPORT_HORIZONS:
        row = summary["by_horizon"][str(horizon)]
        cells = [_pct(row["variants"].get(label, {}).get("median_skill")) for label in labels]
        print(f"| D+{horizon} | {_pct(row['selected_median_skill'])} | " + " | ".join(cells) + " |")
    print("\n## 지금 선택보다 시험 MSE 가 작은 지점 수 (지점 수 중)")
    print("| 예측일수 | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for horizon in REPORT_HORIZONS:
        row = summary["by_horizon"][str(horizon)]
        cells = []
        for label in labels:
            slot = row["variants"].get(label)
            cells.append("—" if not slot else f"{slot['beats_selected']}/{slot['n_stations']}")
        print(f"| D+{horizon} | " + " | ".join(cells) + " |")
    if summary["if_added_to_pool"]:
        print("\n## 후보로 넣었다면 (검증 비율로만 고름)")
        print("| 변형 | 칸 | 바뀌는 칸 | 그중 시험에서 나아짐 | 나빠짐 | 개선율 중앙값 전 | 후 | 평균 전 | 후 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for label, slot in summary["if_added_to_pool"].items():
            print(f"| {label} | {slot['cells']} | {slot['switched']} | {slot['switched_better_on_test']} | {slot['switched_worse_on_test']} | "
                  f"{_pct(slot['median_skill_before'])} | {_pct(slot['median_skill_after'])} | {_pct(slot['mean_skill_before'])} | {_pct(slot['mean_skill_after'])} |")


    if summary.get("future_rain_vs_ridge_future"):
        print("\n## 앞으로의 비를 안다고 가정했을 때 — 개선율 중앙값 (두 실험에 다 있는 지점)")
        print("| 예측일수 | 지점 | 릿지+기상 | 릿지+앞으로의 비 | Chronos-2 수위만 | Chronos-2+앞으로의 비 | Chronos-2 가 릿지보다 나은 지점 |")
        print("|---|---|---|---|---|---|---|")
        for horizon, slot in summary["future_rain_vs_ridge_future"].items():
            print(f"| D+{horizon} | {slot['n_stations']} | {_pct(slot['ridge_arx_median_skill'])} | {_pct(slot['ridge_future_all_median_skill'])} | "
                  f"{_pct(slot['chronos_uni_median_skill'])} | {_pct(slot['chronos_future_rain_median_skill'])} | "
                  f"{slot['chronos_future_rain_beats_ridge_future_all']}/{slot['n_stations']} |")


def run_score(args: argparse.Namespace) -> int:
    paths = sorted(Path(args.pred_dir).glob("*.npz"))
    if not paths:
        print(f"예측 파일이 없습니다: {args.pred_dir}", file=sys.stderr)
        return 2
    runs = [Run(path) for path in paths]
    labels: list[str] = []
    for run in runs:
        if run.label not in labels:
            labels.append(run.label)
    order = {name: i for i, name in enumerate(VARIANTS)}
    labels.sort(key=lambda label: (label.split("@")[0] not in order, order.get(label.split(":")[-1].split("@")[0], 99), label))
    regions = load_regions(Path(args.regions_dir), args.region)
    stations: dict[str, Any] = {}
    for region in regions:
        for station in region["stations"]:
            key = station_key(region["id"], station.id)
            artifact = region["artifacts"][station.id]
            usable = [run for run in runs if key in run.q]
            stations[key] = {
                "region_id": region["id"],
                "station_id": station.id,
                "name": station.name,
                "terrain": station.terrain,
                "split": artifact["split"],
                "horizons": score_station(region["series_set"].series[station.id], artifact, key, usable, region["ridge_future"].get(station.id)),
            }
    payload = _clean({
        "schema": EXPERIMENT_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report_horizons": list(REPORT_HORIZONS),
        "quantiles": list(QUANTILES),
        "labels": labels,
        "runs": [run.meta for run in runs],
        "n_stations": len(stations),
        "summary": summarize(stations, labels),
        "stations": stations,
        "notes_ko": list(NOTES_KO),
    })
    if not args.no_write:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"written {out}")
    print_tables(payload)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("predict", "score", "finetune"):
        p = sub.add_parser(name)
        p.add_argument("--regions-dir", default=str(ROOT / "regions"))
        p.add_argument("--region", action="append", help="지역 id (반복 가능). 비우면 내장 지역 전부")
        if name == "finetune":
            p.add_argument("--out-dir", required=True, help="미세조정한 가중치를 두는 폴더(저장소 밖)")
            p.add_argument("--variant", choices=("uni", "past_cov"), default="uni")
            p.add_argument("--mode", choices=("lora", "full"), default="lora")
            p.add_argument("--model", default=DEFAULT_MODEL)
            p.add_argument("--device", default="cpu")
            p.add_argument("--context", type=int, default=1024)
            p.add_argument("--steps", type=int, default=1000)
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--lr", type=float, default=0.0, help="비우면 lora 1e-5, full 1e-6 (패키지 권장값)")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--threads", type=int, default=0)
            continue
        p.add_argument("--pred-dir", required=True, help="예측 npz 를 두는 폴더(저장소 밖)")
        if name == "predict":
            p.add_argument("--variant", choices=VARIANTS, default="uni")
            p.add_argument("--window", choices=("test", "val"), default="test")
            p.add_argument("--model", default=DEFAULT_MODEL)
            p.add_argument("--label", default="", help="표에 쓸 이름(미세조정한 가중치처럼 기본 모델이 아닐 때)")
            p.add_argument("--device", default="cpu")
            p.add_argument("--context", type=int, default=2048, help="원점마다 넣는 이력 길이(일)")
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--chunk", type=int, default=512, help="한 번에 모델에 넘기는 작업 수(진행 표시 단위)")
            p.add_argument("--threads", type=int, default=0)
        else:
            p.add_argument("--out", default=str(DEFAULT_OUT))
            p.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    return {"predict": run_predict, "score": run_score, "finetune": run_finetune}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
