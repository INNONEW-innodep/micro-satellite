"""Chronos-2 실험 스크립트(scripts/eval_chronos2_zero_shot.py) — 날짜 맞춤과 입력 구성.

실제 모델 대신 '직전값 유지'를 내는 가짜 모델을 끼워 predict → score 전체 경로를 돈다. 원점·예측일수·정답의
맞춤이 옳다면 직전값 유지 대비 개선율은 정확히 0 이어야 한다(torch·chronos 없이 돈다).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REGION = "geum_mainstem"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("eval_chronos2_zero_shot", ROOT / "scripts" / "eval_chronos2_zero_shot.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Tensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def detach(self) -> _Tensor:
        return self

    def cpu(self) -> _Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.array


class _Parameter:
    def numel(self) -> int:
        return 1


class _PersistencePipeline:
    """작업마다 마지막 수위를 모든 예측일·분위에 그대로 낸다."""

    class model:
        @staticmethod
        def parameters() -> list[_Parameter]:
            return [_Parameter()]

    def predict_quantiles(self, tasks: list[Any], prediction_length: int, quantile_levels: list[float], **_: Any) -> tuple[list[_Tensor], None]:
        out = []
        for task in tasks:
            last = np.atleast_2d(task["target"])[:, -1]
            out.append(_Tensor(np.repeat(np.repeat(last[:, None, None], prediction_length, axis=1), len(quantile_levels), axis=2).astype(np.float32)))
        return out, None


@pytest.fixture()
def script(monkeypatch: pytest.MonkeyPatch) -> Any:
    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: None  # type: ignore[attr-defined]
    torch.get_num_threads = lambda: 1  # type: ignore[attr-defined]
    torch.__version__ = "stand-in"  # type: ignore[attr-defined]
    chronos = types.ModuleType("chronos")
    chronos.__version__ = "stand-in"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "chronos", chronos)
    module = _load_script()
    monkeypatch.setattr(module, "load_pipeline", lambda model, device: _PersistencePipeline())
    return module


def _run(script: Any, monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["eval_chronos2_zero_shot.py", *argv])
    assert script.main() == 0


def test_persistence_stand_in_scores_zero_skill(script: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pred = tmp_path / "pred"
    for variant in ("uni", "region_joint"):
        for window in ("test", "val"):
            _run(script, monkeypatch, "predict", "--variant", variant, "--window", window, "--pred-dir", str(pred), "--region", REGION)
    out = tmp_path / "score.json"
    _run(script, monkeypatch, "score", "--pred-dir", str(pred), "--region", REGION, "--out", str(out))

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == script.EXPERIMENT_SCHEMA and payload["labels"] == ["uni", "region_joint"]
    assert payload["report_horizons"] == list(script.REPORT_HORIZONS) and payload["n_stations"] >= 2
    for station in payload["stations"].values():
        for horizon in map(str, script.REPORT_HORIZONS):
            cell = station["horizons"][horizon]
            for label in ("uni", "region_joint"):
                run = cell["chronos"][label]
                assert run["test"]["n"] == cell["n_test"]
                assert abs(run["test"]["skill"]) < 1e-6
                assert abs(run["val"]["ratio_vs_persistence_mean"] - 1.0) < 1e-6
    # 직전값 유지와 같은 후보는 검증 규칙으로 어느 칸에서도 뽑히지 않는다
    for label in ("uni", "region_joint"):
        assert payload["summary"]["if_added_to_pool"][label]["switched"] == 0


def test_future_rain_task_reads_level_up_to_origin_and_rain_after_it(script: Any) -> None:
    region = script.load_regions(ROOT / "regions", [REGION])[0]
    series = region["series_set"].series[region["stations"][0].id]
    origin = series.n - script.HORIZON_MAX - 5
    (task,) = script.station_tasks(series, np.array([origin]), "future_rain", 64)

    assert task["target"].shape == (64,) and task["target"][-1] == np.float32(series.filled[origin])
    assert set(task["past_covariates"]) == set(script.COVARIATES)
    assert all(values.shape == (64,) for values in task["past_covariates"].values())
    assert task["past_covariates"]["rain_mm"][-1] == np.float32(series.exog["rain_mm"][origin])
    # 앞으로 아는 것은 비뿐이다(기온·수위는 원점까지만)
    assert set(task["future_covariates"]) == {"rain_mm"}
    future = task["future_covariates"]["rain_mm"]
    assert future.shape == (script.HORIZON_MAX,)
    np.testing.assert_array_equal(future, np.asarray(series.exog["rain_mm"][origin + 1 : origin + 1 + script.HORIZON_MAX], dtype=np.float32))
    (plain,) = script.station_tasks(series, np.array([origin]), "uni", 64)
    assert set(plain) == {"target"}
